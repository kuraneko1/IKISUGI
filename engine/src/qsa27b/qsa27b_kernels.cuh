#pragma once

#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace strata::qsa27b {

static constexpr int kThreads = 256;
static constexpr int kQsaBlock = 4;
static constexpr int kQsaIdxDim = 128;
static constexpr int kQsaIdxHeads = 4;
static constexpr int kQsaTopBlocks = 512;   // 512 * 4 = 2048 tokens
static constexpr int kQsaAttnSplits = 8;    // Split-K partitions for sparse attention
static constexpr int kQsaTopkParts = 32;    // 32-CTA parallel Top-K partitions for long-context decode/verify
static constexpr int kDfly2Gamma = 5;
static constexpr int kDfly2BlockLen = 6;    // 1 anchor + 5 draft slots
static constexpr int kQsaNativeMaxCtx = 262144;

struct YarnParams {
    float scale = 1.0f;       // <= 1.0f: disabled (100% bit-identical to native RoPE)
    float orig_ctx = 262144.0f;
    float alpha = 1.0f;
    float beta = 32.0f;
    float mscale = 1.0f;
};

inline YarnParams make_yarn_params(float scale, int orig_ctx = kQsaNativeMaxCtx,
                                   float alpha = 1.0f, float beta = 32.0f) {
    YarnParams y{};
    if (scale > 1.0f) {
        y.scale = scale;
        y.orig_ctx = (float) orig_ctx;
        y.alpha = alpha;
        y.beta = beta;
        y.mscale = 0.1f * logf(scale) + 1.0f;
    }
    return y;
}

__device__ __forceinline__ float qsa_yarn_theta(int pos, int p, int n_rot, float base, const YarnParams& yarn) {
    const float base_inv = powf(base, -2.0f * (float) p / (float) n_rot);
    const float wavelen = 6.283185307179586f / base_inv;
    const float ratio = yarn.orig_ctx / wavelen;
    float ramp = (ratio - yarn.alpha) / (yarn.beta - yarn.alpha);
    ramp = fminf(1.0f, fmaxf(0.0f, ramp));
    const float inv_freq = (1.0f - ramp) * (base_inv / yarn.scale) + ramp * base_inv;
    return (float) pos * inv_freq;
}

__device__ __forceinline__ uint32_t qsa_f32_to_ord(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) == 0u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    return sh[0];
}

inline unsigned grid1(int64_t n, int blk = kThreads) {
    return (unsigned) ((n + blk - 1) / blk);
}

inline unsigned rows8(int n) {
    return (unsigned) ((n + 7) / 8);
}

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

__device__ __forceinline__ float qsa_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}
__device__ __forceinline__ uint16_t qsa_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + r) >> 16);
}
__global__ void __launch_bounds__(512) k_gdn_seq(uint16_t* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 bool round_each_step = true) {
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
    for (int r = 0; r < RPG; ++r) s[r] = qsa_bf16_to_f32(__ldcs(&base[r * row_stride]));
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
                const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                s[r] = round_each_step ? qsa_bf16_to_f32(qsa_f32_to_bf16(sr)) : sr;
            }
            if (t + 1 < T) __syncthreads();
        } else {
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(sr, sq[rg * RPG + r], o);
                s[r] = round_each_step ? qsa_bf16_to_f32(qsa_f32_to_bf16(sr)) : sr;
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
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = qsa_f32_to_bf16(s[r]);
}

// Milestone 10: Chunked WY GDN Prefill (B=16, Volta HMMA.884 WMMA Tensor Cores!)
// Inspired by Basalt (gdn_prompt.hpp), ninfer-volta, and flash-linear-attention
static constexpr int kGdnChunk = 16;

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
        const float sv = qsa_bf16_to_f32(__ldcs(&state[(size_t) r * row_stride + head * S + c0 + c]));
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
        state[(size_t) r * row_stride + head * S + c0 + c] = qsa_f32_to_bf16(sm_S_f32[r][c]);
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
                                const int32_t* d_pos, int ctx, float base, float eps, bool write_kv,
                                YarnParams yarn = {}) {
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
        const float theta = (yarn.scale <= 1.0f)
            ? ((float) pos * powf(base, -2.0f * (float) p / (float) n_rot))
            : qsa_yarn_theta(pos, p, n_rot, base, yarn);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        if (yarn.scale > 1.0f) { sn *= yarn.mscale; cs *= yarn.mscale; }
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

__global__ void k_qsa_v2_k_pool_dyn(const __half* k_pre_cache, const float* k_norm_w, __half* idx_pooled,
                                    const int32_t* d_pos, int T, int n_rot, float rope_base, float eps,
                                    YarnParams yarn = {}) {
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int p0 = *d_pos;
    const int blk0 = p0 / kQsaBlock;
    const int n_blks = (p0 + T) / kQsaBlock - blk0;
    if ((int) blockIdx.x >= n_blks) return;
    const int b = blk0 + blockIdx.x;
    const int tid = threadIdx.x;
    float v = 0.0f;
    for (int j = 0; j < kQsaBlock; ++j) {
        v += __half2float(k_pre_cache[(size_t) ((b * kQsaBlock + j) & (kQsaIdxPreRing - 1)) * kQsaIdxDim + tid]);
    }
    v *= (1.0f / (float) kQsaBlock);
    const float inv = rsqrtf(block_sum(v * v, sh) / (float) kQsaIdxDim + eps);
    buf[tid] = v * inv * k_norm_w[tid];
    __syncthreads();
    const int half_r = n_rot / 2;
    const int rope_pos = b * kQsaBlock;
    float out_v = buf[tid];
    if (tid < half_r) {
        const float ang = (yarn.scale <= 1.0f)
            ? ((float) rope_pos / powf(rope_base, (float) (2 * tid) / (float) n_rot))
            : qsa_yarn_theta(rope_pos, tid, n_rot, rope_base, yarn);
        float s, c;
        __sincosf(ang, &s, &c);
        if (yarn.scale > 1.0f) { s *= yarn.mscale; c *= yarn.mscale; }
        out_v = buf[tid] * c - buf[tid + half_r] * s;
    } else if (tid < n_rot) {
        const int j = tid - half_r;
        const float ang = (yarn.scale <= 1.0f)
            ? ((float) rope_pos / powf(rope_base, (float) (2 * j) / (float) n_rot))
            : qsa_yarn_theta(rope_pos, j, n_rot, rope_base, yarn);
        float s, c;
        __sincosf(ang, &s, &c);
        if (yarn.scale > 1.0f) { s *= yarn.mscale; c *= yarn.mscale; }
        out_v = buf[j] * s + buf[tid] * c;
    }
    idx_pooled[(size_t) b * kQsaIdxDim + tid] = __float2half(out_v);
}

__global__ void k_qsa_v2_k_pool(const __half* k_pre_cache, const float* k_norm_w, __half* idx_pooled,
                                int blk0, int n_blks, int n_rot, float rope_base, float eps,
                                YarnParams yarn = {}) {
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int b = blk0 + blockIdx.x;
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
        const float theta = (yarn.scale <= 1.0f)
            ? ((float) p0 * powf(rope_base, -2.0f * (float) p / (float) n_rot))
            : qsa_yarn_theta(p0, p, n_rot, rope_base, yarn);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        if (yarn.scale > 1.0f) { sn *= yarn.mscale; cs *= yarn.mscale; }
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    idx_pooled[(size_t) b * kQsaIdxDim + i] = __float2half(v);
}

__global__ void k_qsa_v2_q_prep(const float* q_raw, const float* q_norm_w, float* q_out,
                                const int32_t* d_pos, int n_rot, float rope_base, float eps,
                                YarnParams yarn = {}) {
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
        const float theta = (yarn.scale <= 1.0f)
            ? ((float) pos * powf(rope_base, -2.0f * (float) p / (float) n_rot))
            : qsa_yarn_theta(pos, p, n_rot, rope_base, yarn);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        if (yarn.scale > 1.0f) { sn *= yarn.mscale; cs *= yarn.mscale; }
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    q_out[((size_t) t * kQsaIdxHeads + h) * kQsaIdxDim + i] = v;
}

__global__ void k_qsa_v2_score(const float* q_idx, const __half* idx_pooled, float* scores,
                               const int32_t* d_pos, int max_blks) {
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
    const __half* kb = idx_pooled + (size_t) b * kQsaIdxDim;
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

// ---- Deterministic 4-Pass 8-Bit Radix Top-K (1 CTA/token; strictly ascending index output) ----
__global__ void __launch_bounds__(256) k_qsa_v2_select_topk(
    const float* __restrict__ scores, int32_t* __restrict__ top_blocks, int32_t* __restrict__ n_sel_out,
    const int32_t* __restrict__ d_pos, int max_blks, int top_k) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    const int n_completed = pos / kQsaBlock;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t* dst = top_blocks + (size_t) t * top_k;
    if (n_completed <= top_k) {
        for (int i = tid; i < n_completed; i += 256) dst[i] = i;
        if (tid == 0) n_sel_out[t] = n_completed;
        return;
    }

    const float* sc = scores + (size_t) t * max_blks;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_bkt;
    __shared__ int s_rem_next;
    __shared__ int s_wgt[8], s_weq[8], s_wbase[8], s_wallow[8];
    __shared__ int s_out_pos, s_eq_rem;

    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    int rem = top_k;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_completed; i += 256) {
            const uint32_t ord = qsa_f32_to_ord(sc[i]);
            if ((ord & mask) == prefix) {
                atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = (int) s_hist[b];
                if (acc + c >= rem) {
                    chosen = (uint32_t) b;
                    s_rem_next = rem - acc;
                    break;
                }
                acc += c;
            }
            s_bkt = chosen;
        }
        __syncthreads();
        prefix |= (s_bkt << shift);
        mask |= (0xFFu << shift);
        rem = s_rem_next;
    }

    const uint32_t thresh_ord = prefix;
    if (tid == 0) {
        s_out_pos = 0;
        s_eq_rem = rem;
        n_sel_out[t] = top_k;
    }
    __syncthreads();

    for (int base = 0; base < n_completed; base += 256) {
        const int i = base + tid;
        const bool valid = (i < n_completed);
        const uint32_t ord = valid ? qsa_f32_to_ord(sc[i]) : 0u;
        const bool is_gt = valid && (ord > thresh_ord);
        const bool is_eq = valid && (ord == thresh_ord);
        const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_wgt[warp] = __popc(gt_mask);
            s_weq[warp] = __popc(eq_mask);
        }
        __syncthreads();
        if (tid == 0) {
            int pos_cur = s_out_pos;
            int eq_cur = s_eq_rem;
            for (int w = 0; w < 8; ++w) {
                const int allow = (s_weq[w] < eq_cur) ? s_weq[w] : eq_cur;
                s_wbase[w] = pos_cur;
                s_wallow[w] = allow;
                pos_cur += s_wgt[w] + allow;
                eq_cur -= allow;
            }
            s_out_pos = pos_cur;
            s_eq_rem = eq_cur;
        }
        __syncthreads();
        const int eq_rank = __popc(eq_mask & ((1u << lane) - 1u));
        const bool keep = is_gt || (is_eq && eq_rank < s_wallow[warp]);
        const uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const int local_off = __popc(keep_mask & ((1u << lane) - 1u));
            dst[s_wbase[warp] + local_off] = i;
        }
        __syncthreads();
    }
}

// ---- 32-CTA Parallel Multi-CTA Radix Top-K for Long-Context Decode/Verify (up to 262K+ tokens) ----
// Eliminates single-SM bottleneck on V100 when T <= 8 and n_completed >= 4096 while producing
// 100% bit-for-bit identical strictly-ascending top_blocks[0..top_k-1] to k_qsa_v2_select_topk!
struct QsaTopkMeta {
    uint32_t b12;
    uint32_t b10_mid;
    uint32_t thresh_ord;
    int rem;
    int done;
    int gt_part[kQsaTopkParts];
    int out_off[kQsaTopkParts];
    int eq_allow[kQsaTopkParts];
};

__global__ void __launch_bounds__(256) k_qsa_v2_topk_p1_hist12(
    const float* __restrict__ scores, uint32_t* __restrict__ phist,
    int32_t* __restrict__ top_blocks, int32_t* __restrict__ n_sel_out,
    QsaTopkMeta* __restrict__ meta_arr, const int32_t* __restrict__ d_pos, int max_blks, int top_k) {
    const int p = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_completed = (*d_pos + t) / kQsaBlock;
    if (n_completed <= top_k) {
        if (p == 0) {
            int32_t* dst = top_blocks + (size_t) t * top_k;
            for (int i = tid; i < n_completed; i += 256) dst[i] = i;
            if (tid == 0) {
                n_sel_out[t] = n_completed;
                meta_arr[t].done = 2;
            }
        }
        return;
    }
    __shared__ uint32_t s_hist[4096];
    for (int b = tid; b < 4096; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const int chunk = (n_completed + kQsaTopkParts - 1) / kQsaTopkParts;
    const int i0 = p * chunk;
    const int i1 = min(n_completed, i0 + chunk);
    const float* sc = scores + (size_t) t * max_blks;
    for (int i = i0 + tid; i < i1; i += 256) {
        atomicAdd(&s_hist[qsa_f32_to_ord(sc[i]) >> 20], 1u);
    }
    __syncthreads();

    uint32_t* dst_h = phist + ((size_t) t * kQsaTopkParts + p) * 4096;
    for (int b = tid; b < 4096; b += 256) dst_h[b] = s_hist[b];
}

__global__ void __launch_bounds__(256) k_qsa_v2_topk_p2_resolve12(
    const uint32_t* __restrict__ phist, QsaTopkMeta* __restrict__ meta_arr,
    int32_t* __restrict__ n_sel_out, const int32_t* __restrict__ d_pos, int top_k) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_completed = (*d_pos + t) / kQsaBlock;
    if (n_completed <= top_k) return;

    __shared__ uint32_t s_tot[4096];
    __shared__ uint32_t s_b12;
    __shared__ int s_rem, s_exact;
    __shared__ int s_gt[kQsaTopkParts];

    const uint32_t* th = phist + (size_t) t * kQsaTopkParts * 4096;
    for (int b = tid; b < 4096; b += 256) {
        uint32_t sum = 0u;
#pragma unroll
        for (int p = 0; p < kQsaTopkParts; ++p) sum += th[(size_t) p * 4096 + b];
        s_tot[b] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        uint32_t chosen = 0u;
        int rem_next = top_k;
        for (int b = 4095; b >= 0; --b) {
            const int c = (int) s_tot[b];
            if (acc + c >= top_k) {
                chosen = (uint32_t) b;
                rem_next = top_k - acc;
                break;
            }
            acc += c;
        }
        s_b12 = chosen;
        s_rem = rem_next;
        s_exact = ((int) s_tot[chosen] == rem_next) ? 1 : 0;
        n_sel_out[t] = top_k;
    }
    if (tid < kQsaTopkParts) s_gt[tid] = 0;
    __syncthreads();

    const int b_star = (int) s_b12;
    // 8 warps -> 4 partitions per warp, 32 lanes sum buckets (b_star + 1 .. 4095) in parallel!
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int p = warp; p < kQsaTopkParts; p += 8) {
        const uint32_t* ph_p = th + (size_t) p * 4096;
        int c = 0;
        for (int b = b_star + 1 + lane; b < 4096; b += 32) c += (int) ph_p[b];
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0) s_gt[p] = c;
    }
    __syncthreads();

    if (tid == 0) {
        QsaTopkMeta& m = meta_arr[t];
        m.b12 = s_b12;
        m.b10_mid = 0u;
        m.rem = s_rem;
        if (s_exact) {
            m.done = 1;
            m.thresh_ord = (s_b12 << 20);
            int off = 0;
            for (int p = 0; p < kQsaTopkParts; ++p) {
                const int eq_c = (int) th[(size_t) p * 4096 + b_star];
                m.out_off[p] = off;
                m.eq_allow[p] = n_completed;
                off += s_gt[p] + eq_c;
            }
        } else {
            m.done = 0;
            for (int p = 0; p < kQsaTopkParts; ++p) m.gt_part[p] = s_gt[p];
        }
    }
}

template <int kStage> // 0: bits 19..10, 1: bits 9..0
__global__ void __launch_bounds__(256) k_qsa_v2_topk_p3_hist10(
    const float* __restrict__ scores, uint32_t* __restrict__ phist,
    const QsaTopkMeta* __restrict__ meta_arr, const int32_t* __restrict__ d_pos, int max_blks) {
    const int p = blockIdx.x;
    const int t = blockIdx.y;
    const QsaTopkMeta& m = meta_arr[t];
    if (m.done != 0) return;

    const int tid = threadIdx.x;
    __shared__ uint32_t s_hist[1024];
    for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const int n_completed = (*d_pos + t) / kQsaBlock;
    const int chunk = (n_completed + kQsaTopkParts - 1) / kQsaTopkParts;
    const int i0 = p * chunk;
    const int i1 = min(n_completed, i0 + chunk);
    const float* sc = scores + (size_t) t * max_blks;
    const uint32_t want_hi = (kStage == 0) ? m.b12 : ((m.b12 << 10) | m.b10_mid);

    for (int i = i0 + tid; i < i1; i += 256) {
        const uint32_t ord = qsa_f32_to_ord(sc[i]);
        if constexpr (kStage == 0) {
            if ((ord >> 20) == want_hi) atomicAdd(&s_hist[(ord >> 10) & 0x3FFu], 1u);
        } else {
            if ((ord >> 10) == want_hi) atomicAdd(&s_hist[ord & 0x3FFu], 1u);
        }
    }
    __syncthreads();

    uint32_t* dst_h = phist + ((size_t) t * kQsaTopkParts + p) * 1024;
    for (int b = tid; b < 1024; b += 256) dst_h[b] = s_hist[b];
}

template <int kStage> // 0: resolve bits 19..10, 1: resolve bits 9..0 (final)
__global__ void __launch_bounds__(256) k_qsa_v2_topk_p4_resolve10(
    const uint32_t* __restrict__ phist, QsaTopkMeta* __restrict__ meta_arr, const int32_t* __restrict__ d_pos) {
    const int t = blockIdx.x;
    QsaTopkMeta& m = meta_arr[t];
    if (m.done != 0) return;

    const int tid = threadIdx.x;
    const int n_completed = (*d_pos + t) / kQsaBlock;
    __shared__ uint32_t s_tot[1024];
    __shared__ uint32_t s_b10;
    __shared__ int s_rem_next, s_exact;
    __shared__ int s_gt_add[kQsaTopkParts];

    const uint32_t* th = phist + (size_t) t * kQsaTopkParts * 1024;
    for (int b = tid; b < 1024; b += 256) {
        uint32_t sum = 0u;
#pragma unroll
        for (int p = 0; p < kQsaTopkParts; ++p) sum += th[(size_t) p * 1024 + b];
        s_tot[b] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        const int rem_in = m.rem;
        int acc = 0;
        uint32_t chosen = 0u;
        int rem_next = rem_in;
        for (int b = 1023; b >= 0; --b) {
            const int c = (int) s_tot[b];
            if (acc + c >= rem_in) {
                chosen = (uint32_t) b;
                rem_next = rem_in - acc;
                break;
            }
            acc += c;
        }
        s_b10 = chosen;
        s_rem_next = rem_next;
        s_exact = ((int) s_tot[chosen] == rem_next) ? 1 : 0;
    }
    if (tid < kQsaTopkParts) s_gt_add[tid] = 0;
    __syncthreads();

    const int b_star = (int) s_b10;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int p = warp; p < kQsaTopkParts; p += 8) {
        const uint32_t* ph_p = th + (size_t) p * 1024;
        int c = 0;
        for (int b = b_star + 1 + lane; b < 1024; b += 32) c += (int) ph_p[b];
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0) s_gt_add[p] = c;
    }
    __syncthreads();

    if (tid == 0) {
        if constexpr (kStage == 0) {
            m.b10_mid = s_b10;
            m.rem = s_rem_next;
            for (int p = 0; p < kQsaTopkParts; ++p) m.gt_part[p] += s_gt_add[p];
            if (s_exact) {
                m.done = 1;
                m.thresh_ord = (m.b12 << 20) | (s_b10 << 10);
                int off = 0;
                for (int p = 0; p < kQsaTopkParts; ++p) {
                    const int eq_c = (int) th[(size_t) p * 1024 + b_star];
                    m.out_off[p] = off;
                    m.eq_allow[p] = n_completed;
                    off += m.gt_part[p] + eq_c;
                }
            }
        } else {
            m.done = 1;
            m.thresh_ord = (m.b12 << 20) | (m.b10_mid << 10) | s_b10;
            int off = 0;
            int eq_rem = s_rem_next;
            for (int p = 0; p < kQsaTopkParts; ++p) {
                const int gt_p = m.gt_part[p] + s_gt_add[p];
                const int eq_c = (int) th[(size_t) p * 1024 + b_star];
                const int allow = (eq_c < eq_rem) ? eq_c : eq_rem;
                m.out_off[p] = off;
                m.eq_allow[p] = allow;
                off += gt_p + allow;
                eq_rem -= allow;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_qsa_v2_topk_p5_gather(
    const float* __restrict__ scores, int32_t* __restrict__ top_blocks,
    const QsaTopkMeta* __restrict__ meta_arr, const int32_t* __restrict__ d_pos, int max_blks, int top_k) {
    const int p = blockIdx.x;
    const int t = blockIdx.y;
    const QsaTopkMeta& m = meta_arr[t];
    if (m.done == 2) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_completed = (*d_pos + t) / kQsaBlock;
    const int chunk = (n_completed + kQsaTopkParts - 1) / kQsaTopkParts;
    const int i0 = p * chunk;
    const int i1 = min(n_completed, i0 + chunk);
    if (i0 >= i1) return;

    const float* sc = scores + (size_t) t * max_blks;
    int32_t* dst = top_blocks + (size_t) t * top_k;
    const uint32_t thresh_ord = m.thresh_ord;

    __shared__ int s_wgt[8], s_weq[8], s_wbase[8], s_wallow[8];
    __shared__ int s_out_pos, s_eq_rem;
    if (tid == 0) {
        s_out_pos = m.out_off[p];
        s_eq_rem = m.eq_allow[p];
    }
    __syncthreads();

    for (int base = i0; base < i1; base += 256) {
        const int i = base + tid;
        const bool valid = (i < i1);
        const uint32_t ord = valid ? qsa_f32_to_ord(sc[i]) : 0u;
        const bool is_gt = valid && (ord > thresh_ord);
        const bool is_eq = valid && (ord == thresh_ord);
        const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_wgt[warp] = __popc(gt_mask);
            s_weq[warp] = __popc(eq_mask);
        }
        __syncthreads();
        if (tid == 0) {
            int pos_cur = s_out_pos;
            int eq_cur = s_eq_rem;
            for (int w = 0; w < 8; ++w) {
                const int allow = (s_weq[w] < eq_cur) ? s_weq[w] : eq_cur;
                s_wbase[w] = pos_cur;
                s_wallow[w] = allow;
                pos_cur += s_wgt[w] + allow;
                eq_cur -= allow;
            }
            s_out_pos = pos_cur;
            s_eq_rem = eq_cur;
        }
        __syncthreads();
        const int eq_rank = __popc(eq_mask & ((1u << lane) - 1u));
        const bool keep = is_gt || (is_eq && eq_rank < s_wallow[warp]);
        const uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const int local_off = __popc(keep_mask & ((1u << lane) - 1u));
            dst[s_wbase[warp] + local_off] = i;
        }
        __syncthreads();
    }
}

inline void launch_qsa_v2_topk_multi_cta(
    const float* scores, int32_t* top_blocks, int32_t* n_sel_out,
    uint32_t* d_phist, QsaTopkMeta* d_meta,
    const int32_t* d_pos, int T, int max_blks, int top_k, cudaStream_t st) {
    const dim3 g32(kQsaTopkParts, T);
    k_qsa_v2_topk_p1_hist12<<<g32, 256, 0, st>>>(scores, d_phist, top_blocks, n_sel_out, d_meta, d_pos, max_blks, top_k);
    k_qsa_v2_topk_p2_resolve12<<<T, 256, 0, st>>>(d_phist, d_meta, n_sel_out, d_pos, top_k);
    k_qsa_v2_topk_p3_hist10<0><<<g32, 256, 0, st>>>(scores, d_phist, d_meta, d_pos, max_blks);
    k_qsa_v2_topk_p4_resolve10<0><<<T, 256, 0, st>>>(d_phist, d_meta, d_pos);
    k_qsa_v2_topk_p3_hist10<1><<<g32, 256, 0, st>>>(scores, d_phist, d_meta, d_pos, max_blks);
    k_qsa_v2_topk_p4_resolve10<1><<<T, 256, 0, st>>>(d_phist, d_meta, d_pos);
    k_qsa_v2_topk_p5_gather<<<g32, 256, 0, st>>>(scores, top_blocks, d_meta, d_pos, max_blks, top_k);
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

// ---- DFly2 Kernels (exact match to src/qsa_dfly2/model.py) ----

__global__ void k_dfly2_prep_qkv_blk(const float* qg, const float* kx, const float* vx,
                                     const float* qw, const float* kw,
                                     float* q_out, float* gate_out, float* k_blk, float* v_blk,
                                     int H, int HKV, int HD, int n_rot, int anchor, float base, float eps,
                                     YarnParams yarn = {}) {
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int head = blockIdx.x, s = blockIdx.y;
    const int pos = anchor + s;
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) s * H + head) * 2 * HD : kx + ((size_t) s * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.0f;
    const float ss = block_sum(v0 * v0, sh);
    const float r = rsqrtf(ss / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (yarn.scale <= 1.0f)
            ? ((float) pos * powf(base, -2.0f * (float) p / (float) n_rot))
            : qsa_yarn_theta(pos, p, n_rot, base, yarn);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        if (yarn.scale > 1.0f) { sn *= yarn.mscale; cs *= yarn.mscale; }
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q_out[((size_t) s * H + head) * HD + i] = v;
        gate_out[((size_t) s * H + head) * HD + i] = qg[((size_t) s * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        k_blk[((size_t) s * HKV + kh) * HD + i] = v;
        v_blk[((size_t) s * HKV + kh) * HD + i] = vx[((size_t) s * HKV + kh) * HD + i];
    }
}

__global__ void k_dfly2_norm_rope(const float* in, const float* w, float* out,
                                  int n_heads, int HD, int n_rot, int pos0, float base, float eps,
                                  YarnParams yarn = {}) {
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int h = blockIdx.x, s = blockIdx.y;
    const int pos = pos0 + s;
    const int i = threadIdx.x;
    const float* src = in + ((size_t) s * n_heads + h) * HD;
    const float v0 = i < HD ? src[i] : 0.0f;
    const float ss = block_sum(v0 * v0, sh);
    const float r = rsqrtf(ss / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * w[i];
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const float theta = (yarn.scale <= 1.0f)
            ? ((float) pos * powf(base, -2.0f * (float) p / (float) n_rot))
            : qsa_yarn_theta(pos, p, n_rot, base, yarn);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        if (yarn.scale > 1.0f) { sn *= yarn.mscale; cs *= yarn.mscale; }
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    out[((size_t) s * n_heads + h) * HD + i] = v;
}

__global__ void k_dfly2_block_attn_part_f16(const float* q, const __half* kc, const __half* vc,
                                            const int32_t* top_blocks, int n_sel, int anchor,
                                            const float* k_blk, const float* v_blk, int B,
                                            float* pacc, float* pm, float* pl,
                                            int H, int HKV, int ctx, float scale) {
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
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
                                          int H, int HKV, int ctx, float scale) {
    constexpr int HD = 256;
    __shared__ float qs[HD];
    __shared__ float sh[32];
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

// ---- Argmax for greedy decoding ----
__global__ void k_argmax(const float* logits, int32_t* out_id, int vocab) {
    __shared__ float smax[8];
    __shared__ int sidx[8];
    const float* row = logits + (size_t) blockIdx.x * vocab;
    float bm = -1e30f;
    int bi = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > bm) {
            bm = v;
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (om > bm || (om == bm && oi < bi)) {
            bm = om;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        smax[threadIdx.x >> 5] = bm;
        sidx[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fm = smax[0];
        int fi = sidx[0];
        for (int w = 1; w < 8; ++w) {
            if (smax[w] > fm || (smax[w] == fm && sidx[w] < fi)) {
                fm = smax[w];
                fi = sidx[w];
            }
        }
        out_id[blockIdx.x] = fi;
    }
}


// ---- Argmax + exact softmax probability (for DSpark-style confidence-scheduled drafting) ----
__global__ void k_argmax_prob(const float* logits, int32_t* out_id, float* out_prob, int vocab) {
    __shared__ float smax[8];
    __shared__ int sidx[8];
    __shared__ float ssum[32];
    const float* row = logits + (size_t) blockIdx.x * vocab;
    float bm = -1e30f;
    int bi = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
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
        smax[0] = fm;
        out_id[blockIdx.x] = fi;
    }
    __syncthreads();
    const float max_v = smax[0];
    float ls = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        ls += __expf(row[i] - max_v);
    }
    const float total = block_sum(ls, ssum);
    if (threadIdx.x == 0) {
        out_prob[blockIdx.x] = (total > 0.0f) ? (1.0f / total) : 0.0f;
    }
}


// ============================================================================
// 64-CTA parallel argmax + softmax max-prob (replaces 1-CTA 248K vocab scan!)
// Uses 64 SMs instead of 1 SM (~20x faster on PG500 / V100).
// ============================================================================
static constexpr int kArgmaxSplits = 64;


// Native Qwen3.8 MTP (blk.64) helpers: eh_proj RMSNorm+concat & Split-K dense causal FP16 attention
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

__global__ void k_mtp_dense_attn_part_f16(const float* q, const __half* kc, const __half* vc,
                                          float* pacc, float* pm, float* pl,
                                          const int32_t* d_pos, int H, int HKV, int ctx, float scale) {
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

    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    const int j_max = (pos < ctx) ? pos : (ctx - 1);
    for (int j = sp; j <= j_max; j += kQsaAttnSplits) {
        const __half* kj = Kh + (size_t) j * HD;
        const __half* vj = Vh + (size_t) j * HD;
        float dot = qs[i] * __half2float(kj[i]);
        dot = block_sum(dot, sh) * scale;
        float mn = fmaxf(m, dot);
        float e1 = (m == -INFINITY) ? 0.0f : expf(m - mn);
        float e2 = expf(dot - mn);
        acc = acc * e1 + e2 * __half2float(vj[i]);
        l = l * e1 + e2;
        m = mn;
    }

    const int out_idx = row * kQsaAttnSplits + sp;
    pacc[(size_t) out_idx * HD + i] = acc;
    if (i == 0) {
        pm[out_idx] = m;
        pl[out_idx] = l;
    }
}

__global__ void k_argmax_part(const float* __restrict__ logits,
                              float* __restrict__ pmax,
                              int32_t* __restrict__ pidx,
                              int vocab,
                              float* __restrict__ pmax2 = nullptr) {
    __shared__ float smax[8], smax2[8];
    __shared__ int sidx[8];
    const int row_i = blockIdx.y;
    const int sp = blockIdx.x;
    const int chunk = (vocab + kArgmaxSplits - 1) / kArgmaxSplits;
    const int i0 = sp * chunk;
    const int i1 = min(vocab, i0 + chunk);
    const float* row = logits + (size_t) row_i * vocab;

    float bm = -1e30f, bm2 = -1e30f;
    int bi = 0;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float v = row[i];
        if (v > bm) { bm2 = bm; bm = v; bi = i; }
        else if (v > bm2) { bm2 = v; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, o);
        const float om2 = __shfl_xor_sync(0xffffffffu, bm2, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (om > bm || (om == bm && oi < bi)) {
            bm2 = fmaxf(bm, om2);
            bm = om;
            bi = oi;
        } else {
            bm2 = fmaxf(bm2, om);
        }
    }
    if ((threadIdx.x & 31) == 0) {
        smax[threadIdx.x >> 5] = bm;
        smax2[threadIdx.x >> 5] = bm2;
        sidx[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fm = smax[0], fm2 = smax2[0];
        int fi = sidx[0];
        for (int w = 1; w < 8; ++w) {
            if (smax[w] > fm || (smax[w] == fm && sidx[w] < fi)) {
                fm2 = fmaxf(fm, smax2[w]);
                fm = smax[w];
                fi = sidx[w];
            } else {
                fm2 = fmaxf(fm2, smax[w]);
            }
        }
        pmax[row_i * kArgmaxSplits + sp] = fm;
        pidx[row_i * kArgmaxSplits + sp] = fi;
        if (pmax2) pmax2[row_i * kArgmaxSplits + sp] = fm2;
    }
}

__global__ void k_argmax_merge(const float* __restrict__ pmax,
                               const int32_t* __restrict__ pidx,
                               int32_t* __restrict__ out_id,
                               float* __restrict__ out_max,
                               const float* __restrict__ pmax2 = nullptr,
                               float* __restrict__ out_margin = nullptr) {
    const int row_i = blockIdx.x;
    const int tid = threadIdx.x;
    float bm = (tid < kArgmaxSplits) ? pmax[row_i * kArgmaxSplits + tid] : -1e30f;
    float bm2 = (pmax2 && tid < kArgmaxSplits) ? pmax2[row_i * kArgmaxSplits + tid] : -1e30f;
    int bi   = (tid < kArgmaxSplits) ? pidx[row_i * kArgmaxSplits + tid] : 0;
    // 64 threads -> 2 warps
    __shared__ float smax[2], smax2[2];
    __shared__ int sidx[2];
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, o);
        const float om2 = __shfl_xor_sync(0xffffffffu, bm2, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (om > bm || (om == bm && oi < bi)) {
            bm2 = fmaxf(bm, om2);
            bm = om;
            bi = oi;
        } else {
            bm2 = fmaxf(bm2, om);
        }
    }
    if ((tid & 31) == 0 && (tid >> 5) < 2) {
        smax[tid >> 5] = bm;
        smax2[tid >> 5] = bm2;
        sidx[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fm = smax[0], fm2 = smax2[0];
        int fi = sidx[0];
        if (smax[1] > fm || (smax[1] == fm && sidx[1] < fi)) {
            fm2 = fmaxf(fm, smax2[1]);
            fm = smax[1];
            fi = sidx[1];
        } else {
            fm2 = fmaxf(fm2, smax[1]);
        }
        out_id[row_i] = fi;
        if (out_max) out_max[row_i] = fm;
        if (out_margin) out_margin[row_i] = fm - fm2;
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
static constexpr int kMlaQ4RowBytes = (kMlaRank / 32) * 18;  // 216 B
static constexpr int kMlaQ8RowBytes = (kMlaRank / 32) * 34;  // 408 B
static constexpr int kMlaKRopeQ8RowBytes = 2 * 34;           // 68 B (64 dims = 2 Q8_0 blocks)

// Pack & prepare Q for MLA: applies q_norm, extracts gate, applies RoPE to [:64],
// outputs q_rope [T, H, 64] (F32) and q_nope_f16 [HKV, G*T, 192] (F16, grouped by KV head).
__global__ void k_mla_q_prep(const float* __restrict__ qg, const float* __restrict__ qw,
                             float* __restrict__ q_rope, __half* __restrict__ q_nope_f16,
                             float* __restrict__ gate, int H, int HKV, int HD, int n_rot,
                             const int32_t* __restrict__ d_pos, int T, float base, float eps,
                             YarnParams yarn = {}) {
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
        const float theta = (yarn.scale <= 1.0f)
            ? ((float) pos * powf(base, -2.0f * (float) p / (float) n_rot))
            : qsa_yarn_theta(pos, p, n_rot, base, yarn);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        if (yarn.scale > 1.0f) { sn *= yarn.mscale; cs *= yarn.mscale; }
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

// Convert F32 [T, 384] -> F16 [T, 384] for batched cuBLAS u_raw = w_uk_raw @ c_raw
__global__ void k_f32_to_f16_flat(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

// Write compressed MLA KV cache:
//  - Quantizes c_raw [T, mla_rank] -> Q4_0 or Q8_0 into mla_c_kv
//  - Computes exact pre-quant FP32 inv_rms[g] from (kr_raw[t,g,:64], u_raw[g,t,:192]) -> mla_k_inv_rms
//  - Applies k_norm[:64] + RoPE to kr_raw -> F16/Q8_0 into mla_k_rope [HKV, ctx, 64]
__global__ void k_mla_kv_write(const float* __restrict__ c_raw, const float* __restrict__ kr_raw,
                               const float* __restrict__ u_raw, const float* __restrict__ kw,
                               uint8_t* __restrict__ c_kv_cache, uint8_t* __restrict__ k_rope_cache,
                               float* __restrict__ k_inv_rms_cache,
                               const int32_t* __restrict__ d_pos, int T, int ctx, int HKV, int HD, int n_rot,
                               float base, float eps, bool use_q8, bool krope_q8, int mla_rank,
                               YarnParams yarn = {}) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    if (pos >= ctx) return;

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
        const __half d_h = __float2half(mx / -8.0f);
        const float d_eff = __half2float(d_h);
        const float inv_d = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
        int q = (int) floorf(x * inv_d + 8.5f);
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        const int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        uint8_t* dst = c_kv_cache + (size_t) pos * q4_row_bytes + (size_t) warp * 18;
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
        uint8_t* dst = c_kv_cache + (size_t) pos * q8_row_bytes + (size_t) warp * 34;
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
            k_inv_rms_cache[(size_t) g * ctx + pos] = rsqrtf(ss / (float) HD + eps);
        }

        // Apply effective k_norm[:64] (already +1.0 in GGUF!) + RoPE (half = 32 == warp size!)
        const float g0 = r0 * kw[lane];
        const float g1 = r1 * kw[lane + 32];
        const float theta = (yarn.scale <= 1.0f)
            ? ((float) pos * powf(base, -2.0f * (float) lane / (float) n_rot))
            : qsa_yarn_theta(pos, lane, n_rot, base, yarn);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        if (yarn.scale > 1.0f) { sn *= yarn.mscale; cs *= yarn.mscale; }
        const float kr0 = g0 * cs - g1 * sn;
        const float kr1 = g0 * sn + g1 * cs;
        if (!krope_q8) {
            __half* kr_dst = reinterpret_cast<__half*>(k_rope_cache) + ((size_t) g * ctx + pos) * n_rot;
            kr_dst[lane]      = __float2half(kr0);
            kr_dst[lane + 32] = __float2half(kr1);
        } else {
            uint8_t* kr_row = k_rope_cache + ((size_t) g * ctx + pos) * kMlaKRopeQ8RowBytes;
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

// Split-K Sparse Absorbed MLA Attention (mla_rank threads = mla_rank/32 warps, 1 warp per Q4_0/Q8_0 block)
// Zero register spill (1 acc reg/thread), zero 4-byte misalignment, FP32 inv_rms.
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
    int H, int HKV, int T, int ctx, int top_k, float scale, bool use_q8, bool krope_q8, int mla_rank) {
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

    const __half* KR_h_f16 = reinterpret_cast<const __half*>(k_rope_cache) + (size_t) kvh * ctx * 64;
    const uint8_t* KR_h_q8 = k_rope_cache + (size_t) kvh * ctx * kMlaKRopeQ8RowBytes;
    const float* IR_h  = k_inv_rms + (size_t) kvh * ctx;
    const int32_t* blks = top_blocks + (size_t) t * top_k;
    const int n_sel = n_sel_arr[t];

    const int b_per_sp = (n_sel + kQsaAttnSplits - 1) / kQsaAttnSplits;
    const int b0 = sp * b_per_sp;
    const int b1 = min(n_sel, b0 + b_per_sp);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int p) {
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
__global__ void k_mla_tc_dequant_c(const uint8_t* __restrict__ c_kv_cache, __half* __restrict__ c_f16,
                                   int L_cur, bool use_q8, int mla_rank) {
    const int p = blockIdx.x;
    if (p >= L_cur) return;
    const int i = threadIdx.x;  // 0..mla_rank-1
    const int warp = i >> 5;
    const int lane = i & 31;
    const int q4_row_bytes = (mla_rank / 32) * 18;
    const int q8_row_bytes = (mla_rank / 32) * 34;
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
    c_f16[(size_t) p * mla_rank + i] = __float2half(c_val);
}

__global__ void k_mla_tc_dequant_kr(const uint8_t* __restrict__ k_rope_cache, __half* __restrict__ kr_f16,
                                    int HKV, int L_cur, int ctx, bool krope_q8) {
    const int p = blockIdx.x;
    const int kvh = blockIdx.y;
    if (p >= L_cur || kvh >= HKV) return;
    const int i = threadIdx.x;  // 0..63
    float val;
    if (krope_q8) {
        const int warp = i >> 5;
        const int lane = i & 31;
        const uint8_t* krb = k_rope_cache + ((size_t) kvh * ctx + p) * kMlaKRopeQ8RowBytes + (size_t) warp * 34;
        const uint16_t raw = (uint16_t) krb[0] | ((uint16_t) krb[1] << 8);
        val = (float) ((int8_t) krb[2 + lane]) * __half2float(__ushort_as_half(raw));
    } else {
        const __half* kr = reinterpret_cast<const __half*>(k_rope_cache) + ((size_t) kvh * ctx + p) * 64;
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

__global__ void __launch_bounds__(256) k_mla_tc_causal_softmax(
    const float* __restrict__ S, const float* __restrict__ k_inv_rms,
    __half* __restrict__ P, int T, int G, int L, int ctx, int p0) {
    __shared__ float sh[32];
    const int row = blockIdx.x;  // 0 .. HKV * G * T - 1
    const int GT = G * T;
    const int kvh = row / GT;
    const int t = (row % GT) / G;
    const int max_j = p0 + t;
    const float* sr = S + (size_t) row * L;
    const float* ir = k_inv_rms + (size_t) kvh * ctx;
    __half* pr = P + (size_t) row * L;

    float mx = -1e30f;
    for (int j = threadIdx.x; j <= max_j && j < L; j += blockDim.x) {
        mx = fmaxf(mx, sr[j] * ir[j]);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = (threadIdx.x < (blockDim.x >> 5)) ? sh[threadIdx.x] : -1e30f;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (threadIdx.x == 0) sh[0] = mx;
    __syncthreads();
    mx = sh[0];

    float sm = 0.0f;
    for (int j = threadIdx.x; j <= max_j && j < L; j += blockDim.x) {
        sm += expf(sr[j] * ir[j] - mx);
    }
    sm = block_sum(sm, sh);
    const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        const float w = (j <= max_j) ? (expf(sr[j] * ir[j] - mx) * inv) : 0.0f;
        pr[j] = __float2half(w);
    }
}

}  // namespace strata::qsa27b

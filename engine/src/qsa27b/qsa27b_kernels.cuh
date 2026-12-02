#pragma once

#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::qsa27b {

static constexpr int kThreads = 256;
static constexpr int kQsaBlock = 4;
static constexpr int kQsaIdxDim = 128;
static constexpr int kQsaIdxHeads = 4;
static constexpr int kQsaTopBlocks = 512;   // 512 * 4 = 2048 tokens
static constexpr int kQsaAttnSplits = 8;    // Split-K partitions for sparse attention
static constexpr int kMtpAttnSplits = 64;   // Split-K partitions for dense MTP Flash-Decode
static constexpr int kMtpKvFp16 = 0;
static constexpr int kMtpKvQ8_0 = 1;
static constexpr int kMtpKvQ4_0 = 2;

__host__ __device__ __forceinline__ size_t mtp_kv_row_bytes(int fmt, int hd) {
    if (fmt == kMtpKvFp16) return (size_t) hd * 2;
    if (fmt == kMtpKvQ8_0) return (size_t) (hd / 32) * 34;
    return (size_t) (hd / 32) * 18;
}
static constexpr int kMlaDecSplits = 32;        // Split-K partitions for Shared-KV WMMA decode/verify/DFly2 MLA
static constexpr int kIdxScoreDecodeCTAs = 160; // Fixed persistent grid (2 CTAs/SM x 80 SMs) for long-context decode/verify
static constexpr int kDfly2Gamma = 5;
static constexpr int kDfly2BlockLen = 6;    // 1 anchor + 5 draft slots

struct TreeDesc {
    int32_t n;                  // 1 <= T <= 8
    int32_t max_depth;          // max(depth[0..n-1])
    int8_t  parent[8];          // parent[0] = -1
    int8_t  depth[8];           // depth[0] = 0
    int8_t  anc_at_depth[8][8]; // [t][d] = node index at depth d along root->t (-1 if d > depth[t])
    int8_t  branch_start;       // first node of Branch B (or n if single-branch)
    int8_t  pad[3];
};

struct TreePath {
    int32_t node[8];            // root->accepted leaf indices, node[0] == 0
    int32_t n_kept;             // 1 <= n_kept <= 8
};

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
    const float res = sh[0];
    __syncthreads();
    return res;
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
                s[r] = qsa_bf16_to_f32(qsa_f32_to_bf16(fmaf(g, s[r], sk[rg * RPG + r] * delta)));
            }
            if (t + 1 < T) __syncthreads();
        } else {
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(sr, sq[rg * RPG + r], o);
                s[r] = qsa_bf16_to_f32(qsa_f32_to_bf16(sr));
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
    for (int r = 0; r < RPG; ++r) s[r] = qsa_bf16_to_f32(__ldcs(&base[r * row_stride]));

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
                s[r] = qsa_bf16_to_f32(qsa_f32_to_bf16(fmaf(g, s[r], sk[rg * RPG + r] * delta)));
            }
            __syncthreads();
        } else {
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(sr, sq[rg * RPG + r], o);
                s[r] = qsa_bf16_to_f32(qsa_f32_to_bf16(sr));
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
    for (int r = 0; r < RPG; ++r) s[r] = qsa_bf16_to_f32(__ldcs(&base[r * row_stride]));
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
            s[r] = qsa_bf16_to_f32(qsa_f32_to_bf16(fmaf(g, s[r], sk[rg * RPG + r] * delta)));
        }
        if (k + 1 < path.n_kept) __syncthreads();
    }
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
                                    const int32_t* d_pos, int T, int max_blks, int n_rot, float rope_base, float eps) {
    __shared__ float sh[32];
    __shared__ float buf[kQsaIdxDim];
    const int p0 = *d_pos;
    const int blk0 = p0 / kQsaBlock;
    const int n_blks = (p0 + T) / kQsaBlock - blk0;
    if ((int) blockIdx.x >= n_blks) return;
    const int b = blk0 + blockIdx.x;
    if (b < 0 || b >= max_blks) return;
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
    idx_pooled[(size_t) b * kQsaIdxDim + tid] = __float2half(out_v);
}

__global__ void k_qsa_v2_k_pool(const __half* k_pre_cache, const float* k_norm_w, __half* idx_pooled,
                                int blk0, int n_blks, int n_rot, float rope_base, float eps) {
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
        const float theta = (float) p0 * powf(rope_base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    idx_pooled[(size_t) b * kQsaIdxDim + i] = __float2half(v);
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

// Volta HMMA.884 Tiled Indexer Scoring for Prefill (T_tile=16 x B_tile=64, 34.8 KB static SMEM -> 2 CTAs/SM)
// Reuses idx_pooled across 16 query tokens (16x HBM bandwidth reduction) + causal early tile skip!
__global__ void __launch_bounds__(256, 2)
k_qsa_v2_score_wmma(const float* __restrict__ q_idx,
                    const __half* __restrict__ idx_pooled,
                    float* __restrict__ scores,
                    const int32_t* __restrict__ d_pos,
                    int T, int max_blks) {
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
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int row = idx >> 4;
        const int col = (idx & 15) * 8;
        const int b = b_base + row;
        int4 v = make_int4(0, 0, 0, 0);
        if (b < max_blks) {
            v = __ldg(reinterpret_cast<const int4*>(idx_pooled + (size_t) b * kQsaIdxDim + col));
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
__global__ void __launch_bounds__(256, 2)
k_qsa_v2_score_decode(const float* __restrict__ q_idx,
                      const __half* __restrict__ idx_pooled,
                      float* __restrict__ scores,
                      const int32_t* __restrict__ d_pos,
                      int T, int max_blks) {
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

    for (int b = g_warp; b < max_comp; b += n_warps) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(idx_pooled + (size_t) b * kQsaIdxDim + lane * 4));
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

__global__ void __launch_bounds__(256, 2)
k_qsa_v2_score_decode_tree(const float* __restrict__ q_idx,
                           const __half* __restrict__ idx_pooled,
                           const __half* __restrict__ idx_pool_tmp,
                           float* __restrict__ scores,
                           const int32_t* __restrict__ d_pos,
                           const TreeDesc* __restrict__ td,
                           int T, int max_blks) {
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

    for (int b = g_warp; b < max_comp; b += n_warps) {
        float2 f0 = make_float2(0.0f, 0.0f), f1 = make_float2(0.0f, 0.0f);
        if (b < b_star) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(idx_pooled + (size_t) b * kQsaIdxDim + lane * 4));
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

// ---- DFly2 Kernels (exact match to src/qsa_dfly2/model.py) ----

__global__ void k_dfly2_prep_qkv_blk(const float* qg, const float* kx, const float* vx,
                                     const float* qw, const float* kw,
                                     float* q_out, float* gate_out, float* k_blk, float* v_blk,
                                     int H, int HKV, int HD, int n_rot, int anchor, float base, float eps,
                                     const int32_t* d_anchor = nullptr) {
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int head = blockIdx.x, s = blockIdx.y;
    const int pos = (d_anchor ? *d_anchor : anchor) + s;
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
        const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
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
                                  const int32_t* d_anchor = nullptr, int anchor_off = 0) {
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int h = blockIdx.x, s = blockIdx.y;
    const int pos = (d_anchor ? (*d_anchor + anchor_off) : pos0) + s;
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
        const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    out[((size_t) s * n_heads + h) * HD + i] = v;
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

__global__ void k_mtp_dense_attn_merge_f16(const float* __restrict__ pacc,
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
        std::fprintf(stderr, "strata-qsa27b: MTP Flash-Decode requires HD=256 and G=6 (got H=%d HKV=%d HD=%d)\n", H, HKV, HD);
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
            std::fprintf(stderr, "strata-qsa27b: unsupported MTP KV format pair k=%d v=%d\n", k_fmt, v_fmt);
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
                               float base, float eps, bool use_q8, bool krope_q8, int mla_rank) {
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
        mx = __shfl_sync(0xffffffffu, mx, 0);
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
        const float theta = (float) pos * powf(base, -2.0f * (float) lane / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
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

// FoRE Tree MLA KV write: stores at physical slot (pos0 + t) while applying RoPE at logical depth (pos0 + td->depth[t])
__global__ void k_mla_kv_write_tree(const float* __restrict__ c_raw, const float* __restrict__ kr_raw,
                                     const float* __restrict__ u_raw, const float* __restrict__ kw,
                                     uint8_t* __restrict__ c_kv_cache, uint8_t* __restrict__ k_rope_cache,
                                     float* __restrict__ k_inv_rms_cache,
                                     const int32_t* __restrict__ d_pos, const TreeDesc* __restrict__ td,
                                     int T, int ctx, int HKV, int HD, int n_rot,
                                     float base, float eps, bool use_q8, bool krope_q8, int mla_rank) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    if (pos >= ctx) return;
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
            k_inv_rms_cache[(size_t) g * ctx + pos] = rsqrtf(ss / (float) HD + eps);
        }

        const float g0 = r0 * kw[lane];
        const float g1 = r1 * kw[lane + 32];
        const float theta = (float) rope_pos * powf(base, -2.0f * (float) lane / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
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
    const int pos = pos0 + (int) td->depth[t];

    const int i = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;
    const int q4_row_bytes = (mla_rank / 32) * 18;
    const int q8_row_bytes = (mla_rank / 32) * 34;

    const float ql_i = q_lat[(((size_t) kvh * (G * T)) + (size_t) t * G + gh) * mla_rank + i];
    const float qr_i = (i < 64) ? q_rope[((size_t) t * H + h) * 64 + i] : 0.0f;

    const __half* KR_h_f16 = reinterpret_cast<const __half*>(k_rope_cache) + (size_t) kvh * ctx * 64;
    const uint8_t* KR_h_q8 = k_rope_cache + (size_t) kvh * ctx * kMlaKRopeQ8RowBytes;
    const float* IR_h = k_inv_rms + (size_t) kvh * ctx;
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

// Volta HMMA.884 Shared-KV Sparse Flash-MLA Prefill Kernel (1 CTA per query token t, sharing KV across all 24 heads!)
// Assumes H == 24, HKV == 4 (G = 6), n_rot == 64, and mla_rank R in {256, 384, 512}.
template <int R, bool KV_Q8, bool KROPE_Q8>
__global__ void __launch_bounds__(256, 1)
k_qsa_mla_sparse_flash_wmma(
    const float* __restrict__ q_rope,         // [T, 24, 64]
    const float* __restrict__ q_lat,          // [4, 6*T, R]
    const uint8_t* __restrict__ c_kv_cache,   // [ctx, (R/32) * (KV_Q8 ? 34 : 18)]
    const uint8_t* __restrict__ k_rope_cache, // [4, ctx, KROPE_Q8 ? 68 : 128]
    const float* __restrict__ k_inv_rms,      // [4, ctx]
    const int32_t* __restrict__ top_blocks,   // [T, top_k]
    const int32_t* __restrict__ n_sel_arr,    // [T]
    __half* __restrict__ out_lat_f16,         // [4, 6*T, R]
    const int32_t* __restrict__ d_pos,
    int T, int ctx, int top_k, float scale) {
    using namespace nvcuda;
    constexpr int H = 24, HKV = 4, G = 6;
    constexpr int C_STRIDE = R + 8;
    constexpr int NB = R / 32;
    constexpr int NV = R / 64;
    constexpr int ROW_BYTES = KV_Q8 ? (NB * 34) : (NB * 18);

    extern __shared__ char smem_raw[];
    __half* sh_q_lat = reinterpret_cast<__half*>(smem_raw);                     // 24 * C_STRIDE
    __half* sh_c     = sh_q_lat + 24 * C_STRIDE;                                // 32 * C_STRIDE
    __half* sh_qr    = sh_c + 32 * C_STRIDE;                                    // 34 * 72 (rows 24..33 zeroed)
    __half* sh_kr    = sh_qr + 34 * 72;                                         // 4 * 32 * 72
    float*  sh_s0    = reinterpret_cast<float*>(sh_kr + 4 * 32 * 72);           // 32 * 36
    float*  sh_s1    = sh_s0 + 32 * 36;                                         // 32 * 36
    __half* sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);              // 24 * 40
    float*  sh_ir    = reinterpret_cast<float*>(sh_p + 24 * 40);                // 4 * 32
    float*  sh_m     = sh_ir + 4 * 32;                                          // 24
    float*  sh_l     = sh_m + 24;                                               // 24
    float*  sh_alpha = sh_l + 24;                                               // 24
    int32_t* sh_pos  = reinterpret_cast<int32_t*>(sh_alpha + 24);               // 32
    float*  sh_s_rope = reinterpret_cast<float*>(sh_kr);                        // 4 * 16 * 36 = 9,216 B <= 18,432 B

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pos = (*d_pos) + t;

    // 1. Prologue: load q_lat -> sh_q_lat [24][R], q_rope -> sh_qr [0..23][64], zero sh_qr[24..33][64]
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
        // Step 1: resolve 32 KV positions in sh_pos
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

        // Step 2: dequantize 32 rows (c_kv, k_rope, k_inv_rms) cleanly into SMEM (safe 2-byte alignment)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp_id + i * 8;
            const int p = sh_pos[r];
            __half* dst_c = sh_c + r * C_STRIDE;
            if (p < 0) {
#pragma unroll
                for (int b = 0; b < NB; ++b) dst_c[b * 32 + lane] = __float2half(0.0f);
                for (int kvh = 0; kvh < HKV; ++kvh) {
                    __half* dst_kr = sh_kr + (kvh * 32 + r) * 72;
                    dst_kr[lane] = __float2half(0.0f);
                    dst_kr[lane + 32] = __float2half(0.0f);
                }
                if (lane < HKV) sh_ir[lane * 32 + r] = 0.0f;
            } else {
                const uint8_t* c_row = c_kv_cache + (size_t) p * ROW_BYTES;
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
                        const uint8_t* krb0 = k_rope_cache + ((size_t) kvh * ctx + p) * kMlaKRopeQ8RowBytes;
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
                        const __half* krp = reinterpret_cast<const __half*>(k_rope_cache) + ((size_t) kvh * ctx + p) * 64;
                        dst_kr[lane] = __ldg(krp + lane);
                        dst_kr[lane + 32] = __ldg(krp + lane + 32);
                    }
                }
                if (lane < HKV) {
                    sh_ir[lane * 32 + r] = __ldg(k_inv_rms + (size_t) lane * ctx + p);
                }
            }
        }
        __syncthreads();

        // Step 3: Q_rope @ K_rope^T WMMA (reuses sh_kr as sh_s_rope after sync!)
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

        // Step 4: Q_lat @ C^T WMMA (split-K halves over R across warps 0..3 / 4..7)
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

        // Step 5: Online Softmax across 24 heads x 32 KV columns (192 threads = 8 threads/head x 4 cols)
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

        // Step 6: P @ C WMMA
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

    // Epilogue: normalize and write [4, 6*T, R] FP16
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

// Split-K Shared-KV Volta HMMA.884 Flash-MLA Decode/Verify/DFly2 Kernel.
// Uses kMlaDecSplits CTAs per query token t so T=1..8 saturates V100 while reading c_kv 1x/24 heads & k_rope 1x/6 heads.
// Emits UNNORMALIZED sums to pacc + max/sumexp to pm/pl for bit-exact k_qsa_mla_splitk_merge_lse reduction.
template <int R, bool KV_Q8, bool KROPE_Q8, bool IS_DFLY2_CTX, bool IS_TREE = false>
__global__ void __launch_bounds__(256, 1)
k_qsa_mla_decode_splitk_wmma(
    const float* __restrict__ q_rope,         // [T, 24, 64]
    const float* __restrict__ q_lat,          // [4, 6*T, R]
    const uint8_t* __restrict__ c_kv_cache,   // [ctx, (R/32) * (KV_Q8 ? 34 : 18)]
    const uint8_t* __restrict__ k_rope_cache, // [4, ctx, KROPE_Q8 ? 68 : 128]
    const float* __restrict__ k_inv_rms,      // [4, ctx]
    const int32_t* __restrict__ top_blocks,   // [T, top_k] if !IS_DFLY2_CTX else [top_k]
    const int32_t* __restrict__ n_sel_arr,    // [T] if !IS_DFLY2_CTX else [1]
    float* __restrict__ pacc,                 // [T * 24 * kMlaDecSplits, R]
    float* __restrict__ pm,                   // [T * 24 * kMlaDecSplits]
    float* __restrict__ pl,                   // [T * 24 * kMlaDecSplits]
    const int32_t* __restrict__ d_pos,        // target: d_pos; DFly2: d_anchor
    int T, int ctx, int top_k, float scale,
    const TreeDesc* __restrict__ td = nullptr) {
    using namespace nvcuda;
    constexpr int H = 24, HKV = 4, G = 6;
    constexpr int C_STRIDE = R + 8;
    constexpr int NB = R / 32;
    constexpr int NV = R / 64;
    constexpr int ROW_BYTES = KV_Q8 ? (NB * 34) : (NB * 18);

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
    __half* sh_q_lat = reinterpret_cast<__half*>(smem_raw);                     // 24 * C_STRIDE
    __half* sh_c     = sh_q_lat + 24 * C_STRIDE;                                // 32 * C_STRIDE
    __half* sh_qr    = sh_c + 32 * C_STRIDE;                                    // 34 * 72
    __half* sh_kr    = sh_qr + 34 * 72;                                         // 4 * 32 * 72
    float*  sh_s0    = reinterpret_cast<float*>(sh_kr + 4 * 32 * 72);           // 32 * 36
    float*  sh_s1    = sh_s0 + 32 * 36;                                         // 32 * 36
    __half* sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);              // 24 * 40
    float*  sh_ir    = reinterpret_cast<float*>(sh_p + 24 * 40);                // 4 * 32
    float*  sh_m     = sh_ir + 4 * 32;                                          // 24
    float*  sh_l     = sh_m + 24;                                               // 24
    float*  sh_alpha = sh_l + 24;                                               // 24
    int32_t* sh_pos  = reinterpret_cast<int32_t*>(sh_alpha + 24);               // 32
    float*  sh_s_rope = reinterpret_cast<float*>(sh_kr);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 1. Prologue: load q_lat -> sh_q_lat [24][R], q_rope -> sh_qr [0..23][64], zero sh_qr[24..33][64]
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

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp_id + i * 8;
            const int p = sh_pos[r];
            __half* dst_c = sh_c + r * C_STRIDE;
            if (p < 0) {
#pragma unroll
                for (int b = 0; b < NB; ++b) dst_c[b * 32 + lane] = __float2half(0.0f);
                for (int kvh = 0; kvh < HKV; ++kvh) {
                    __half* dst_kr = sh_kr + (kvh * 32 + r) * 72;
                    dst_kr[lane] = __float2half(0.0f);
                    dst_kr[lane + 32] = __float2half(0.0f);
                }
                if (lane < HKV) sh_ir[lane * 32 + r] = 0.0f;
            } else {
                const uint8_t* c_row = c_kv_cache + (size_t) p * ROW_BYTES;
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
                        const uint8_t* krb0 = k_rope_cache + ((size_t) kvh * ctx + p) * kMlaKRopeQ8RowBytes;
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
                        const __half* krp = reinterpret_cast<const __half*>(k_rope_cache) + ((size_t) kvh * ctx + p) * 64;
                        dst_kr[lane] = __ldg(krp + lane);
                        dst_kr[lane + 32] = __ldg(krp + lane + 32);
                    }
                }
                if (lane < HKV) {
                    sh_ir[lane * 32 + r] = __ldg(k_inv_rms + (size_t) lane * ctx + p);
                }
            }
        }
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

    // Epilogue: store sh_m / sh_l FIRST before aliasing smem_raw with sh_out, then store unnormalized pacc [T, 24, splits, R]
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
    __syncthreads();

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

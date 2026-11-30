#pragma once

#include <cuda_fp16.h>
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
static constexpr int kDfly2Gamma = 5;
static constexpr int kDfly2BlockLen = 6;    // 1 anchor + 5 draft slots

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
                s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            }
            if (t + 1 < T) __syncthreads();
        } else {
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(s[r], sq[rg * RPG + r], o);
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
    k_pre_cache[(size_t) pos * kQsaIdxDim + i] = __float2half(v * r * pre_w[i]);
}

__global__ void k_qsa_v2_k_pool_dyn(const __half* k_pre_cache, const float* k_norm_w, __half* idx_pooled,
                                    const int32_t* d_pos, int T, int n_rot, float rope_base, float eps) {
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
        v += __half2float(k_pre_cache[(size_t) (b * kQsaBlock + j) * kQsaIdxDim + tid]);
    }
    v *= (1.0f / (float) kQsaBlock);
    const float inv = rsqrtf(block_sum(v * v, sh) / (float) kQsaIdxDim + eps);
    buf[tid] = v * inv * (1.0f + k_norm_w[tid]);
    __syncthreads();
    const int half_r = n_rot / 2;
    const int rope_pos = b * kQsaBlock + (kQsaBlock - 1);
    float out_v = buf[tid];
    if (tid < half_r) {
        const float ang = (float) rope_pos / powf(rope_base, (float) (2 * tid) / (float) n_rot);
        float s, c;
        __sincosf(ang, &s, &c);
        out_v = buf[tid] * c - buf[tid + half_r] * s;
    } else if (tid < n_rot) {
        const int j = tid - half_r;
        const float ang = (float) rope_pos / powf(rope_base, (float) (2 * j) / (float) n_rot);
        float s, c;
        __sincosf(ang, &s, &c);
        out_v = buf[j] * s + buf[tid] * c;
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
        acc += __half2float(k_pre_cache[(size_t) (p0 + j) * kQsaIdxDim + i]);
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

__global__ void k_qsa_v2_select_topk(const float* scores, int32_t* top_blocks, int32_t* n_sel_out,
                                     const int32_t* d_pos, int max_blks, int top_k) {
    const int pos0 = *d_pos;
    const int t = blockIdx.x;
    const int pos = pos0 + t;
    const int n_completed = pos / kQsaBlock;
    int32_t* dst = top_blocks + (size_t) t * top_k;
    if (n_completed <= top_k) {
        for (int i = threadIdx.x; i < n_completed; i += blockDim.x) dst[i] = i;
        if (threadIdx.x == 0) n_sel_out[t] = n_completed;
        return;
    }
    __shared__ float s_lo, s_hi;
    __shared__ int s_cnt;
    __shared__ float sh_min[8], sh_max[8];
    const float* sc = scores + (size_t) t * max_blks;
    float lmin = 1e30f, lmax = -1e30f;
    for (int i = threadIdx.x; i < n_completed; i += blockDim.x) {
        const float v = sc[i];
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    if ((threadIdx.x & 31) == 0) {
        sh_min[threadIdx.x >> 5] = lmin;
        sh_max[threadIdx.x >> 5] = lmax;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mn = sh_min[0], mx = sh_max[0];
        for (int w = 1; w < 8; ++w) {
            mn = fminf(mn, sh_min[w]);
            mx = fmaxf(mx, sh_max[w]);
        }
        s_lo = mn;
        s_hi = mx;
    }
    __syncthreads();
    for (int iter = 0; iter < 24; ++iter) {
        const float mid = 0.5f * (s_lo + s_hi);
        int lc = 0;
        for (int i = threadIdx.x; i < n_completed; i += blockDim.x) {
            if (sc[i] > mid) ++lc;
        }
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        atomicAdd(&s_cnt, lc);
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_cnt > top_k) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }
    const float thresh = s_hi;
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n_completed; i += blockDim.x) {
        if (sc[i] > thresh) {
            const int idx = atomicAdd(&s_cnt, 1);
            if (idx < top_k) dst[idx] = i;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_completed; i += blockDim.x) {
        if (s_cnt >= top_k) break;
        if (sc[i] <= thresh && sc[i] >= s_lo) {
            const int idx = atomicAdd(&s_cnt, 1);
            if (idx < top_k) dst[idx] = i;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) n_sel_out[t] = min(s_cnt, top_k);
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
                                     int H, int HKV, int HD, int n_rot, int anchor, float base, float eps) {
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
                                  int n_heads, int HD, int n_rot, int pos0, float base, float eps) {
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

}  // namespace strata::qsa27b

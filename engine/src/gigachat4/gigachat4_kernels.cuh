#pragma once
// src/gigachat4/gigachat4_kernels.cuh - Full-GPU CUDA kernels for GigaChat 4 (zero CPU fallback).
#include <mma.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700 && __CUDA_ARCH__ != 720
#error "Volta SM70/SM72 WMMA fragment mapping required"
#endif

#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace strata::gigachat4 {

__device__ __forceinline__ float h2f_u8(const uint8_t* p) {
    uint16_t u = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---- Basic elementwise & RMSNorm ----

__global__ void k_rmsnorm_f32(const float* __restrict__ x,
                              const float* __restrict__ w,
                              float* __restrict__ y,
                              int n,
                              float eps) {
    __shared__ float smem[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float) n + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n; i += blockDim.x) {
        y[i] = x[i] * inv * w[i];
    }
}

__global__ void k_rmsnorm_heads_f32(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ y,
                                    int head_dim,
                                    float eps) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xh = x + h * head_dim;
    float* yh = y + h * head_dim;
    float sum = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float smem[32];
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v / (float) head_dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < head_dim; i += blockDim.x) {
        yh[i] = xh[i] * inv * w[i];
    }
}

__global__ void k_silu_inplace_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

__global__ void k_mul_sigmoid_scale_f32(float* __restrict__ dst,
                                        const float* __restrict__ gate,
                                        int n,
                                        float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 1.0f / (1.0f + expf(-gate[i]));
        dst[i] = dst[i] * s * scale;
    }
}

__global__ void k_add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_scale_inplace_f32(float* __restrict__ dst, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= s;
}

__global__ void k_swiglu_clamp_f32(const float* __restrict__ gate,
                                   const float* __restrict__ up,
                                   float* __restrict__ out,
                                   int n,
                                   float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = fminf(gate[i], limit);
        float u = fmaxf(-limit, fminf(limit, up[i]));
        float silu_g = g / (1.0f + expf(-g));
        out[i] = silu_g * u;
    }
}

__global__ void k_softcap_f32(float* __restrict__ x, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = cap * tanhf(x[i] / cap);
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        if (idx < n4) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx);
            const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
            const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
            uint2 out;
            out.x = *reinterpret_cast<const uint32_t*>(&h0);
            out.y = *reinterpret_cast<const uint32_t*>(&h1);
            reinterpret_cast<uint2*>(dst)[idx] = out;
        }
    } else if (idx < n) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}

// Split q_all [n_head, d_nope + d_rot] -> q_nope [n_head, d_nope] & q_pe [n_head, d_rot] in 1 launch
__global__ void k_split_q_mla_f32(const float* __restrict__ q_all,
                                  float* __restrict__ q_nope,
                                  float* __restrict__ q_pe,
                                  int n_head,
                                  int d_nope,
                                  int d_rot) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int d_tot = d_nope + d_rot;
    const float* src = q_all + h * d_tot;
    for (int i = tid; i < d_tot; i += blockDim.x) {
        if (i < d_nope) {
            q_nope[h * d_nope + i] = src[i];
        } else {
            q_pe[h * d_rot + (i - d_nope)] = src[i];
        }
    }
}

// ---- YaRN RoPE ----

__device__ __forceinline__ float yarn_ramp(float low, float high, int i0) {
    const float y = ((float) i0 / 2.0f - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__global__ void k_rope_yarn_f32(float* __restrict__ x,
                                int n_heads,
                                int head_stride,
                                int n_rot,
                                int pos,
                                int neox_mode,
                                float freq_base,
                                float freq_scale,
                                float ext_factor,
                                float attn_factor,
                                float corr_dim0,
                                float corr_dim1) {
    const int h = blockIdx.x;
    const int pair = threadIdx.x;
    if (pair >= n_rot / 2) return;

    const int i0 = 2 * pair;
    const float theta_extrap = (float) pos * powf(freq_base, -(float) i0 / (float) n_rot);
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float ramp_mix = yarn_ramp(corr_dim0, corr_dim1, i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= (1.0f + 0.1f * logf(1.0f / freq_scale));
    }
    const float c = cosf(theta) * mscale;
    const float s = sinf(theta) * mscale;

    float* xh = x + h * head_stride;
    int idx0 = neox_mode ? pair : i0;
    int idx1 = neox_mode ? (pair + n_rot / 2) : (i0 + 1);
    float v0 = xh[idx0];
    float v1 = xh[idx1];
    xh[idx0] = v0 * c - v1 * s;
    xh[idx1] = v0 * s + v1 * c;
}

// ---- SSM Conv1D + SiLU + GDN L2Norm / AlphaBeta / RepeatInterleave ----

__global__ void k_ssm_conv1d_silu_f32(float* __restrict__ conv_state,
                                      const float* __restrict__ qkv_in,
                                      const float* __restrict__ w_conv,
                                      float* __restrict__ conv_out,
                                      int conv_channels) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_channels) return;

    const float s0 = conv_state[0 * conv_channels + c];
    const float s1 = conv_state[1 * conv_channels + c];
    const float s2 = conv_state[2 * conv_channels + c];
    const float s3 = qkv_in[c];

    const float* wc = w_conv + c * 4;
    float acc = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + s3 * wc[3];
    conv_out[c] = acc / (1.0f + expf(-acc));

    conv_state[0 * conv_channels + c] = s1;
    conv_state[1 * conv_channels + c] = s2;
    conv_state[2 * conv_channels + c] = s3;
}

__global__ void k_gdn_l2norm_f32(float* __restrict__ x, int head_dim, float eps) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float* xh = x + h * head_dim;
    float sum = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float smem[32];
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = rsqrtf(fmaxf(v, eps * eps));
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < head_dim; i += blockDim.x) xh[i] *= inv;
}

__global__ void k_gdn_alpha_beta_f32(const float* __restrict__ alpha_in,
                                     const float* __restrict__ beta_in,
                                     const float* __restrict__ dt_bias,
                                     const float* __restrict__ ssm_a,
                                     float* __restrict__ gate_out,
                                     float* __restrict__ beta_out,
                                     int n_v_heads) {
    int h = threadIdx.x;
    if (h >= n_v_heads) return;
    float b = beta_in[h];
    beta_out[h] = 1.0f / (1.0f + expf(-b));

    float a = alpha_in[h] + dt_bias[h];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[h] = ssm_a[h] * sp;
}

__global__ void k_repeat_interleave_heads_f32(const float* __restrict__ src,
                                              float* __restrict__ dst,
                                              int h_k,
                                              int rep,
                                              int head_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = h_k * rep * head_dim;
    if (idx >= total) return;
    const int d = idx % head_dim;
    const int h_out = idx / head_dim;
    const int h_in = h_out / rep;
    dst[idx] = src[h_in * head_dim + d];
}

// ---- MLA KV Cache & V100 Tensor-Core DSA Indexer + Full-GPU Radix Top-K ----

__global__ void k_store_kv_f16(const float* __restrict__ kv_cmpr,
                               const float* __restrict__ k_pe,
                               __half* __restrict__ k_cache_row,
                               int kv_lora_rank,
                               int n_rot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_lora_rank) {
        k_cache_row[i] = __float2half_rn(kv_cmpr[i]);
    } else if (i < kv_lora_rank + n_rot) {
        k_cache_row[i] = __float2half_rn(k_pe[i - kv_lora_rank]);
    }
}

__global__ void k_concat_q_mla_f32(const float* __restrict__ q_nope,
                                   const float* __restrict__ q_pe,
                                   float* __restrict__ Qcur,
                                   int n_head,
                                   int kv_lora_rank,
                                   int n_rot) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int dk = kv_lora_rank + n_rot;
    for (int i = tid; i < dk; i += blockDim.x) {
        Qcur[h * dk + i] = (i < kv_lora_rank) ? q_nope[h * kv_lora_rank + i] : q_pe[h * n_rot + (i - kv_lora_rank)];
    }
}

// After cuBLAS FP16 Tensor-Core GEMM computes dots[t, h] = dot(ik_cache[t], iq[h]) (row-major [seq_len, 64]):
// scores[t] = sum_{h=0..63} iw[h] * max(0.0f, dots[t, h])
__global__ void k_indexer_relu_wsum_f32(const float* __restrict__ dots,   // [seq_len, 64]
                                        const float* __restrict__ iw,     // [64] (pre-scaled)
                                        float* __restrict__ scores,       // [seq_len]
                                        int seq_len,
                                        int n_idx_head) {
    const int t = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x; // 32
    if (t >= seq_len) return;

    const float* row = dots + (size_t) t * n_idx_head;
    float sum = 0.0f;
    for (int h = lane; h < n_idx_head; h += 32) {
        float v = row[h];
        if (v > 0.0f) sum += iw[h] * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) scores[t] = sum;
}

// Order-preserving float -> uint32 (bigger float => bigger uint32)
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

// 4-pass 8-bit GPU Radix Select for top-K (zero D2H sync)
struct RadixTopKState {
    uint32_t hist[256];
    uint32_t prefix;
    uint32_t mask;
    int32_t remaining;
    uint32_t out_count;
};

__global__ void k_radix_init(RadixTopKState* st, int k) {
    if (threadIdx.x < 256) st->hist[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
        st->prefix = 0;
        st->mask = 0;
        st->remaining = k;
        st->out_count = 0;
    }
}

__global__ void k_radix_hist(const float* __restrict__ scores, int seq_len, int shift, RadixTopKState* st) {
    __shared__ uint32_t sh[256];
    const int tid = threadIdx.x;
    if (tid < 256) sh[tid] = 0;
    __syncthreads();

    const uint32_t prefix = st->prefix;
    const uint32_t mask = st->mask;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < seq_len; i += stride) {
        uint32_t o = f32_to_ord(scores[i]);
        if ((o & mask) == prefix) {
            uint32_t bin = (o >> shift) & 0xFFu;
            atomicAdd(&sh[bin], 1u);
        }
    }
    __syncthreads();
    if (tid < 256 && sh[tid] > 0) {
        atomicAdd(&st->hist[tid], sh[tid]);
    }
}

// Phase 33c: Parallel 256-thread prefix-sum radix bin pick + coalesced hist clear (replaces 1-thread serial loop)
__global__ void k_radix_pick_bin(int shift, RadixTopKState* st) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rem = st->remaining;
    const int b = 255 - tid;
    const int c = (int) st->hist[b];
    __syncthreads();
    st->hist[tid] = 0;

    int val = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    __shared__ int s_wsum[8];
    if (lane == 31) s_wsum[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 8) ? s_wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 8) s_wsum[lane] = wv;
    }
    __syncthreads();
    const int wbase = (warp > 0) ? s_wsum[warp - 1] : 0;
    const int psum = wbase + val;
    const int prev = psum - c;
    if ((tid == 0 || prev < rem) && rem <= psum) {
        st->prefix |= ((uint32_t) b << shift);
        st->mask |= (0xFFu << shift);
        st->remaining = rem - prev;
    }
}

__global__ void k_radix_emit_gt(const float* __restrict__ scores,
                                int seq_len,
                                int k,
                                RadixTopKState* st,
                                int32_t* __restrict__ sel_idx) {
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) > thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

__global__ void k_radix_emit_eq(const float* __restrict__ scores,
                                int seq_len,
                                int k,
                                RadixTopKState* st,
                                int32_t* __restrict__ sel_idx) {
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) == thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

// Direct sparse-gather MLA Attention (1 block per head, 256 threads)
__global__ void k_mla_sparse_attn_f16(const float* __restrict__ Qcur,
                                      const __half* __restrict__ k_cache,
                                      const int32_t* __restrict__ sel_idx,
                                      float* __restrict__ out,
                                      int n_sel,
                                      int kv_lora_rank,
                                      int n_rot,
                                      float kq_scale) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;  // 256 threads
    const int dk = kv_lora_rank + n_rot;  // 576

    __shared__ float q_sh[576];
    for (int i = tid; i < dk; i += blockDim.x) q_sh[i] = Qcur[h * dk + i];
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float dot_smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int s = 0; s < n_sel; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half* kr = k_cache + (size_t) pos * dk;

        float partial = 0.0f;
        for (int i = tid; i < dk; i += blockDim.x) {
            partial += q_sh[i] * __half2float(kr[i]);
        }
        for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
        if (lane == 0) dot_smem[warp] = partial;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? dot_smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[0] = v * kq_scale;
        }
        __syncthreads();
        const float logit = dot_smem[0];

        const float next_max = fmaxf(m_max, logit);
        const float alpha = expf(m_max - next_max);
        const float p = expf(logit - next_max);
        l_sum = l_sum * alpha + p;
        m_max = next_max;

        acc0 = acc0 * alpha + p * __half2float(kr[tid]);
        acc1 = acc1 * alpha + p * __half2float(kr[tid + 256]);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* oh = out + h * kv_lora_rank;
    oh[tid] = acc0 * inv_l;
    oh[tid + 256] = acc1 * inv_l;
}

// ---- Full-GPU MoE Router (parallel) & Zero-Sync Fused Q4_K/Q6_K Expert Kernels ----

__global__ void k_moe_sigmoid_topk_f32(const float* __restrict__ logits,
                                       const float* __restrict__ exp_probs_b,
                                       int32_t* __restrict__ out_ids,
                                       float* __restrict__ out_weights,
                                       int n_expert,
                                       int top_k,
                                       float weights_scale) {
    __shared__ float s_probs[256];
    __shared__ float s_scores[256];
    const int tid = threadIdx.x;
    if (tid < n_expert) {
        float p = 1.0f / (1.0f + expf(-logits[tid]));
        s_probs[tid] = p;
        s_scores[tid] = p + (exp_probs_b ? exp_probs_b[tid] : 0.0f);
    }
    __syncthreads();
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_i = 0;
            float best_s = -1e30f;
            for (int i = 0; i < n_expert; ++i) {
                if (s_scores[i] > best_s) {
                    best_s = s_scores[i];
                    best_i = i;
                }
            }
            out_ids[k] = best_i;
            out_weights[k] = s_probs[best_i];
            wsum += s_probs[best_i];
            s_scores[best_i] = -1e30f;
        }
        const float inv = weights_scale / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) out_weights[k] *= inv;
    }
}

// Dot product of 1 Q4_K row (n_in elements, multiple of 256) with x[n_in] across 1 warp (32 lanes).
__device__ __forceinline__ float dot_q4k_row_warp(const uint8_t* __restrict__ row_ptr,
                                                  const float* __restrict__ x,
                                                  int n_blocks,
                                                  int lane) {
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 144;
        const float d = h2f_u8(blk);
        const float dmin = h2f_u8(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + b * 256;

        // 8 sub-blocks of 32 elements: lane reads 1 element per sub-block
        #pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
            int sc0, m0, sc1, m1;
            get_scale_min_k4_dev(2 * j64,     scales, sc0, m0);
            get_scale_min_k4_dev(2 * j64 + 1, scales, sc1, m1);
            const uint8_t qv = qs[32 * j64 + lane];
            const float w0 = d * (float) sc0 * (float) (qv & 0xF) - dmin * (float) m0;
            const float w1 = d * (float) sc1 * (float) (qv >> 4)  - dmin * (float) m1;
            acc += w0 * xb[64 * j64 + lane] + w1 * xb[64 * j64 + 32 + lane];
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

// Fused MoE Gate + Up + SwiGLU-Clamp for all top-K experts in 1 launch (zero D2H sync)
// Grid: (n_ff_exp / 4, top_k), Block: (128) = 4 warps -> 4 rows per block
__global__ void k_moe_q4k_gate_up_swiglu_f32(const uint8_t* __restrict__ gate_exps,
                                             const uint8_t* __restrict__ up_exps,
                                             const float* __restrict__ x,
                                             const int32_t* __restrict__ moe_ids,
                                             float* __restrict__ act_out,  // [top_k, n_ff_exp]
                                             int n_in,
                                             int n_ff_exp,
                                             size_t exp_bytes,
                                             float clamp_limit) {
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_ff_exp) return;

    const int eid = moe_ids[k_slot];
    const int n_blocks = n_in / 256;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const uint8_t* wg_row = gate_exps + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
    const uint8_t* wu_row = up_exps   + (size_t) eid * exp_bytes + (size_t) row * row_bytes;

    const float g_val = dot_q4k_row_warp(wg_row, x, n_blocks, lane);
    const float u_val = dot_q4k_row_warp(wu_row, x, n_blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, clamp_limit);
        float u = fmaxf(-clamp_limit, fminf(clamp_limit, u_val));
        act_out[k_slot * n_ff_exp + row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Dot product of 1 Q6_K row (n_in elements, multiple of 256) with x[n_in] across 1 warp (32 lanes).
__device__ __forceinline__ float dot_q6k_row_warp(const uint8_t* __restrict__ row_ptr,
                                                  const float* __restrict__ x,
                                                  int n_blocks,
                                                  int lane) {
    float acc = 0.0f;
    const int is = lane >> 4;  // 0 or 1
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 210;
        const float d = h2f_u8(blk + 208);
        const float* xb = x + b * 256;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk + 64 * n;
            const uint8_t* qh = blk + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + 8 * n;
            const uint8_t qhv = qh[lane];
            const uint8_t ql0 = ql[lane];
            const uint8_t ql1 = ql[lane + 32];

            int q0 = (ql0 & 0xF) | (((qhv >> 0) & 3) << 4);
            int q1 = (ql1 & 0xF) | (((qhv >> 2) & 3) << 4);
            int q2 = (ql0 >> 4)  | (((qhv >> 4) & 3) << 4);
            int q3 = (ql1 >> 4)  | (((qhv >> 6) & 3) << 4);

            const float* xn = xb + 128 * n;
            acc += d * (
                (float) sc[is + 0] * (float) (q0 - 32) * xn[lane] +
                (float) sc[is + 2] * (float) (q1 - 32) * xn[lane + 32] +
                (float) sc[is + 4] * (float) (q2 - 32) * xn[lane + 64] +
                (float) sc[is + 6] * (float) (q3 - 32) * xn[lane + 96]
            );
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

// Fused MoE Down (Q6_K) + Weighted Combine + Shared Expert Add in 1 launch (zero D2H sync)
// Grid: (n_embd / 4), Block: (128) = 4 warps
template <int QTYPE>
__global__ void k_moe_down_combine_f32(const uint8_t* __restrict__ down_exps,
                                       const float* __restrict__ act_in,     // [top_k, n_ff_exp]
                                       const int32_t* __restrict__ moe_ids,  // [top_k]
                                       const float* __restrict__ moe_w,      // [top_k]
                                       const float* __restrict__ shared_out, // [n_embd]
                                       float* __restrict__ out,              // [n_embd]
                                       int n_ff_exp,
                                       int n_embd,
                                       int top_k,
                                       size_t exp_bytes) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_embd) return;

    const int n_blocks = n_ff_exp / 256;
    constexpr size_t blk_bytes = (QTYPE == 12) ? 144 : 210;
    const size_t row_bytes = (size_t) n_blocks * blk_bytes;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int eid = moe_ids[k];
        const float w = moe_w[k];
        const uint8_t* wd_row = down_exps + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
        const float val = (QTYPE == 12)
            ? dot_q4k_row_warp(wd_row, act_in + k * n_ff_exp, n_blocks, lane)
            : dot_q6k_row_warp(wd_row, act_in + k * n_ff_exp, n_blocks, lane);
        if (lane == 0) total += val * w;
    }
    if (lane == 0) {
        out[row] = total + (shared_out ? shared_out[row] : 0.0f);
    }
}

// ---- Full-GPU 2-pass Argmax ----

__global__ void k_argmax_pass1_f32(const float* __restrict__ x,
                                   int n,
                                   float* __restrict__ blk_vals,
                                   int32_t* __restrict__ blk_ids) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = x[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_id[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_id[tid] = s_id[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_vals[blockIdx.x] = s_val[0];
        blk_ids[blockIdx.x] = s_id[0];
    }
}

__global__ void k_argmax_pass2_f32(const float* __restrict__ blk_vals,
                                   const int32_t* __restrict__ blk_ids,
                                   int n_blks,
                                   int32_t* __restrict__ out_id) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    const int tid = threadIdx.x;
    s_val[tid] = (tid < n_blks) ? blk_vals[tid] : -1e30f;
    s_id[tid] = (tid < n_blks) ? blk_ids[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_id[tid] = s_id[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_id[0] = s_id[0];
}


// ==== FUSED OPTIMIZATION KERNELS (Phase 2.5) ====

// 1. Single-launch Fused Gated RMSNorm (rank=16, dim <= 2560) + optional fused residual add & copy!
// Replaces 5 launches (rmsnorm + gemv_up + silu + gemv_down + mul_sigmoid_scale) + optional residual add/copy.
// Block: 256 threads (8 warps).
__global__ void k_fused_gated_rmsnorm_f32(const float* __restrict__ x,
                                          const float* __restrict__ w,
                                          const float* __restrict__ gate_up,   // [16, dim] row-major
                                          const float* __restrict__ gate_down, // [dim, 16] row-major
                                          float* __restrict__ out,             // [dim]
                                          float* __restrict__ residual_add,    // optional: if non-null, residual_add[i] += val; out[i] = residual_add[i]
                                          int dim,
                                          float eps,
                                          float post_scale) {
    __shared__ float s_x[2560];
    __shared__ float s_wsum[8];
    __shared__ float s_mid[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Step 1: Load x & compute sum of squares
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = x[i];
        s_x[i] = v;
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if (lane == 0) s_wsum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_wsum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) s_wsum[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];

    for (int i = tid; i < dim; i += 256) {
        s_x[i] = s_x[i] * inv * w[i];
    }
    __syncthreads();

    // Step 2: gate_up [16, dim] * s_x -> silu -> s_mid[16] (8 warps x 2 rows each)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = warp + pass * 8;
        const float* gu = gate_up + (size_t) r * dim;
        float acc = 0.0f;
        for (int i = lane; i < dim; i += 32) {
            acc += gu[i] * s_x[i];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            s_mid[r] = acc / (1.0f + expf(-acc));
        }
    }
    __syncthreads();

    // Step 3: gate_down [dim, 16] * s_mid -> sigmoid -> * 2.0 * s_x * post_scale (+ optional residual_add)
    for (int i = tid; i < dim; i += 256) {
        const float* gd = gate_down + (size_t) i * 16;
        float g = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            g += gd[r] * s_mid[r];
        }
        float val = s_x[i] * (2.0f / (1.0f + expf(-g))) * post_scale;
        if (residual_add) {
            float res = residual_add[i] + val;
            residual_add[i] = res;
            if (out && out != residual_add) out[i] = res;
        } else {
            out[i] = val;
        }
    }
}

// 2. Single-launch 32-head MLA K_b absorption (Q5_0, [128, 512, 32]) + Qcur concat!
// Replaces 32x (quantize_q8_1 + native_mmvq) + k_concat_q_mla_f32 (65 launches -> 1 launch!)
// Grid: (512 / 4, 32) = (128, 32), Block: 128 (4 warps -> 4 output rows per block)
__global__ void k_mla_kb_absorb_concat_q5_0_f32(const uint8_t* __restrict__ k_b, // [32, 512, 4 blocks x 22B]
                                                const float* __restrict__ q_nope, // [32, 128]
                                                const float* __restrict__ q_pe,   // [32, 64]
                                                float* __restrict__ Qcur,         // [32, 576]
                                                size_t k_b_head_bytes) {
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    __shared__ float s_q[128];
    if (threadIdx.x < 128) s_q[threadIdx.x] = q_nope[h * 128 + threadIdx.x];
    // Also copy q_pe[h, 0..63] into Qcur[h, 512..575] in blockIdx.x == 0
    if (blockIdx.x == 0 && threadIdx.x < 64) {
        Qcur[h * 576 + 512 + threadIdx.x] = q_pe[h * 64 + threadIdx.x];
    }
    __syncthreads();

    if (row >= 512) return;

    const uint8_t* row_ptr = k_b + (size_t) h * k_b_head_bytes + (size_t) row * (4 * 22);
    const int b_half = lane >> 4;  // 0 or 1
    const int j = lane & 15;       // 0..15

    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int b = pass * 2 + b_half;
        const uint8_t* blk = row_ptr + b * 22;
        const float d = h2f_u8(blk);
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) |
                            ((uint32_t) blk[4] << 16) | ((uint32_t) blk[5] << 24);
        const uint8_t qs = blk[6 + j];
        const int xh0 = ((qh >> j) << 4) & 0x10;
        const int xh1 = (qh >> (j + 12)) & 0x10;
        const float w0 = (float) (((qs & 0x0F) | xh0) - 16) * d;
        const float w1 = (float) (((qs >> 4)   | xh1) - 16) * d;
        acc += w0 * s_q[b * 32 + j] + w1 * s_q[b * 32 + j + 16];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        Qcur[h * 576 + row] = acc;
    }
}

// 3. Single-launch 32-head MLA V_b projection (Q4_K, [512, 128, 32]) + fused sigmoid gate!
// Replaces 32x (quantize_q8_1 + native_mmvq) + k_mul_sigmoid_scale_f32 (65 launches -> 1 launch!)
// Grid: (128 / 4, 32) = (32, 32), Block: 128 (4 warps)
__global__ void k_mla_vb_gate_q4_k_f32(const uint8_t* __restrict__ v_b,      // [32, 128, 2 blocks x 144B]
                                       const float* __restrict__ mla_ctx,    // [32, 512]
                                       const float* __restrict__ mla_gate,   // [32, 128]
                                       float* __restrict__ mla_vout,         // [32, 128]
                                       size_t v_b_head_bytes) {
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    __shared__ float s_ctx[512];
    for (int i = threadIdx.x; i < 512; i += 128) s_ctx[i] = mla_ctx[h * 512 + i];
    __syncthreads();

    if (row >= 128) return;
    const uint8_t* row_ptr = v_b + (size_t) h * v_b_head_bytes + (size_t) row * (2 * 144);
    const float val = dot_q4k_row_warp(row_ptr, s_ctx, 2, lane);
    if (lane == 0) {
        const float g = mla_gate[h * 128 + row];
        mla_vout[h * 128 + row] = val / (1.0f + expf(-g));
    }
}

// 4. Single-launch Fused MoE Router (F32 GEMV [2560->192] + sigmoid + exp_probs_b + Top-8 + norm * scale)
// Block: 256 threads (8 warps); each warp handles 24 experts of 192.
__global__ void k_fused_moe_router_f32(const float* __restrict__ W,           // [192, 2560] F32
                                       const float* __restrict__ x,           // [2560]
                                       const float* __restrict__ exp_probs_b, // [192]
                                       int32_t* __restrict__ out_ids,         // [8]
                                       float* __restrict__ out_weights,       // [8]
                                       int n_embd,
                                       int n_expert,
                                       int top_k,
                                       float weights_scale) {
    __shared__ float s_x[2560];
    __shared__ float s_probs[256];
    __shared__ float s_scores[256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < n_embd; i += 256) s_x[i] = x[i];
    __syncthreads();

    for (int e = warp; e < n_expert; e += 8) {
        const float* we = W + (size_t) e * n_embd;
        float acc = 0.0f;
        for (int i = lane; i < n_embd; i += 32) {
            acc += we[i] * s_x[i];
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            float p = 1.0f / (1.0f + expf(-acc));
            s_probs[e] = p;
            s_scores[e] = p + (exp_probs_b ? exp_probs_b[e] : 0.0f);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_i = 0;
            float best_s = -1e30f;
            for (int i = 0; i < n_expert; ++i) {
                if (s_scores[i] > best_s) {
                    best_s = s_scores[i];
                    best_i = i;
                }
            }
            out_ids[k] = best_i;
            out_weights[k] = s_probs[best_i];
            wsum += s_probs[best_i];
            s_scores[best_i] = -1e30f;
        }
        const float inv = weights_scale / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) out_weights[k] *= inv;
    }
}

// 5. Shared-memory cached MoE Gate+Up+SwiGLU-Clamp (loads x[2560] once per block instead of 8x!)
__global__ void k_moe_q4k_gate_up_swiglu_smem_f32(const uint8_t* __restrict__ gate_exps,
                                                  const uint8_t* __restrict__ up_exps,
                                                  const float* __restrict__ x,
                                                  const int32_t* __restrict__ moe_ids,
                                                  float* __restrict__ act_out,  // [top_k, n_ff_exp]
                                                  int n_in,
                                                  int n_ff_exp,
                                                  size_t exp_bytes,
                                                  float clamp_limit) {
    __shared__ float s_x[2560];
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) s_x[i] = x[i];
    __syncthreads();

    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_ff_exp) return;

    const int eid = moe_ids[k_slot];
    const int n_blocks = n_in / 256;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const uint8_t* wg_row = gate_exps + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
    const uint8_t* wu_row = up_exps   + (size_t) eid * exp_bytes + (size_t) row * row_bytes;

    const float g_val = dot_q4k_row_warp(wg_row, s_x, n_blocks, lane);
    const float u_val = dot_q4k_row_warp(wu_row, s_x, n_blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, clamp_limit);
        float u = fmaxf(-clamp_limit, fminf(clamp_limit, u_val));
        act_out[k_slot * n_ff_exp + row] = (g / (1.0f + expf(-g))) * u;
    }
}


__global__ void k_gated_norm_up_silu_f32(const float* __restrict__ norm_x,
                                         const float* __restrict__ gate_up, // [16, dim]
                                         float* __restrict__ mid,           // [16]
                                         int dim) {
    const int r = blockIdx.x;  // 0..15
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* gu = gate_up + (size_t) r * dim;
    float acc = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        acc += gu[i] * norm_x[i];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) mid[r] = v / (1.0f + expf(-v));
    }
}

__global__ void k_gated_norm_down_apply_f32(const float* __restrict__ norm_x,
                                            const float* __restrict__ gate_down, // [dim, 16]
                                            const float* __restrict__ mid,       // [16]
                                            float* __restrict__ out,
                                            float* __restrict__ residual_add,
                                            int dim,
                                            float post_scale) {
    __shared__ float s_mid[16];
    if (threadIdx.x < 16) s_mid[threadIdx.x] = mid[threadIdx.x];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float* gd = gate_down + (size_t) i * 16;
    float g = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) g += gd[r] * s_mid[r];
    float val = norm_x[i] * (2.0f / (1.0f + expf(-g))) * post_scale;
    if (residual_add) {
        float res = residual_add[i] + val;
        residual_add[i] = res;
        if (out && out != residual_add) out[i] = res;
    } else {
        out[i] = val;
    }
}

// Multi-SM MoE router GEMV (48 blocks x 4 warps = 192 warps = 1 warp per expert!) -> logits[192]
__global__ void k_moe_router_gemv_f32(const float* __restrict__ W, // [192, 2560]
                                      const float* __restrict__ x, // [2560]
                                      float* __restrict__ logits,  // [192]
                                      int n_embd,
                                      int n_expert) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + warp;
    if (e >= n_expert) return;
    const float* we = W + (size_t) e * n_embd;
    float acc = 0.0f;
    for (int i = lane; i < n_embd; i += 32) {
        acc += we[i] * x[i];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) logits[e] = acc;
}


// ==== Phase 3: V100 Native __dp4a MoE Kernels (Q4_K x Q8_1 & Q6_K x Q8_1) ====

struct Q81BlockDev {
    half2 ds;
    int8_t qs[32];
};

// Q4_K x Q8_1 warp dot product using __dp4a (32 lanes = 8 sub-blocks x 4 threads/sub-block)
__device__ __forceinline__ float dot_q4k_q81_warp(const uint8_t* __restrict__ row_ptr,
                                                  const Q81BlockDev* __restrict__ x_q8,
                                                  int n_blocks,
                                                  int lane) {
    const int sub = lane >> 2;   // 0..7
    const int t   = lane & 3;    // 0..3 (8 elements per thread)
    const int j64 = sub >> 1;    // 0..3
    const int hi  = sub & 1;     // 0 or 1
    const int shift = hi * 4;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 144;
        const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
        const float d = dm.x, dmin = dm.y;
        int sc, m;
        get_scale_min_k4_dev(sub, blk + 4, sc, m);

        const uint2 qr = __ldg(reinterpret_cast<const uint2*>(blk + 16 + 32 * j64 + 8 * t));
        const int32_t v0 = (int32_t) ((qr.x >> shift) & 0x0F0F0F0Fu);
        const int32_t v1 = (int32_t) ((qr.y >> shift) & 0x0F0F0F0Fu);

        const Q81BlockDev* xb = x_q8 + b * 8 + sub;
        const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 8 * t);
        const int32_t x0 = xq32[0], x1 = xq32[1];

        int sumi = __dp4a(v0, x0, 0);
        sumi = __dp4a(v1, x1, sumi);

        const float2 dsf = __half22float2(xb->ds);
        acc += d * (float) sc * dsf.x * (float) sumi;
        if (t == 0) {
            acc -= dmin * (float) m * dsf.y;
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

// Q6_K x Q8_1 warp dot product using __dp4a (32 lanes = 8 sub-blocks x 4 threads/sub-block)
__device__ __forceinline__ uint2 ldg_u2_align2(const uint8_t* __restrict__ p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    const uint32_t w0 = (uint32_t) __ldg(p16 + 0) | ((uint32_t) __ldg(p16 + 1) << 16);
    const uint32_t w1 = (uint32_t) __ldg(p16 + 2) | ((uint32_t) __ldg(p16 + 3) << 16);
    return make_uint2(w0, w1);
}

__device__ __forceinline__ float dot_q6k_q81_warp(const uint8_t* __restrict__ row_ptr,
                                                  const Q81BlockDev* __restrict__ x_q8,
                                                  int n_blocks,
                                                  int lane) {
    const int sub = lane >> 2;   // 0..7
    const int t   = lane & 3;    // 0..3 (8 elements per thread)
    const int n   = sub >> 2;    // 0 or 1
    const int qu  = sub & 3;     // 0..3
    const int ql_shift = (qu >= 2) ? 4 : 0;
    const int qh_shift = qu * 2;
    const int sc_idx   = 2 * qu + (t >> 1);  // t=0,1 -> 2*qu+0; t=2,3 -> 2*qu+1

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 210;
        const float d = h2f_u8(blk + 208);
        const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192)[8 * n + sc_idx];

        const uint8_t* qlp = blk + 64 * n + ((qu & 1) ? 32 : 0) + 8 * t;
        const uint8_t* qhp = blk + 128 + 32 * n + 8 * t;
        const uint2 qlr = ldg_u2_align2(qlp);
        const uint2 qhr = ldg_u2_align2(qhp);

        const int32_t v0 = (int32_t) (((qlr.x >> ql_shift) & 0x0F0F0F0Fu) | (((qhr.x >> qh_shift) & 0x03030303u) << 4));
        const int32_t v1 = (int32_t) (((qlr.y >> ql_shift) & 0x0F0F0F0Fu) | (((qhr.y >> qh_shift) & 0x03030303u) << 4));

        const Q81BlockDev* xb = x_q8 + b * 8 + sub;
        const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 8 * t);
        const int32_t x0 = xq32[0], x1 = xq32[1];

        int sumi = __dp4a(v0, x0, 0);
        sumi = __dp4a(v1, x1, sumi);
        int sum32 = __dp4a(0x20202020, x0, 0);
        sum32 = __dp4a(0x20202020, x1, sum32);

        const float d_x = __low2float(xb->ds);
        acc += d * (float) sc * d_x * (float) (sumi - sum32);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void k_moe_q4k_gate_up_swiglu_dp4a_f32(const uint8_t* __restrict__ gate_exps,
                                                  const uint8_t* __restrict__ up_exps,
                                                  const void* __restrict__ x_q8_1,
                                                  const int32_t* __restrict__ moe_ids,
                                                  float* __restrict__ act_out,  // [top_k, n_ff_exp]
                                                  int n_in,
                                                  int n_ff_exp,
                                                  size_t exp_bytes,
                                                  float clamp_limit) {
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_ff_exp) return;

    const int eid = moe_ids[k_slot];
    const int n_blocks = n_in / 256;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const uint8_t* wg_row = gate_exps + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
    const uint8_t* wu_row = up_exps   + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
    const Q81BlockDev* xq = reinterpret_cast<const Q81BlockDev*>(x_q8_1);

    const float g_val = dot_q4k_q81_warp(wg_row, xq, n_blocks, lane);
    const float u_val = dot_q4k_q81_warp(wu_row, xq, n_blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, clamp_limit);
        float u = fmaxf(-clamp_limit, fminf(clamp_limit, u_val));
        act_out[k_slot * n_ff_exp + row] = (g / (1.0f + expf(-g))) * u;
    }
}

template <int QTYPE>
__global__ void k_moe_down_combine_dp4a_f32(const uint8_t* __restrict__ down_exps,
                                            const void* __restrict__ act_q8_1,    // [top_k, n_ff_exp/32 Q81BlockDev]
                                            const int32_t* __restrict__ moe_ids,
                                            const float* __restrict__ moe_w,
                                            const float* __restrict__ shared_out,
                                            float* __restrict__ out,
                                            int n_ff_exp,
                                            int n_embd,
                                            int top_k,
                                            size_t exp_bytes) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_embd) return;

    const int n_blocks = n_ff_exp / 256;
    constexpr size_t blk_bytes = (QTYPE == 12) ? 144 : 210;
    const size_t row_bytes = (size_t) n_blocks * blk_bytes;
    const Q81BlockDev* aq_base = reinterpret_cast<const Q81BlockDev*>(act_q8_1);
    const int q8_per_exp = n_ff_exp / 32;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int eid = moe_ids[k];
        const float w = moe_w[k];
        const uint8_t* wd_row = down_exps + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
        const Q81BlockDev* aq = aq_base + k * q8_per_exp;
        const float val = (QTYPE == 12)
            ? dot_q4k_q81_warp(wd_row, aq, n_blocks, lane)
            : dot_q6k_q81_warp(wd_row, aq, n_blocks, lane);
        if (lane == 0) total += val * w;
    }
    if (lane == 0) {
        out[row] = total + (shared_out ? shared_out[row] : 0.0f);
    }
}


// ==== Phase 4: Split-K FlashDecoding for Sparse MLA Attention (V100 80-SM saturation) ====

// Grid: (n_head=32, split_k), Block: 256 (8 warps)
// Each block handles a slice [s_begin, s_end) of sel_idx[0..n_sel-1].
// Uses half2 vectorized loads for K_cache[pos, 0..575] (288 half2 = 576 halfs).
__global__ void k_mla_sparse_attn_splitk_f16(const float* __restrict__ Qcur,      // [32, 576]
                                             const __half* __restrict__ k_cache,  // [max_ctx, 576]
                                             const int32_t* __restrict__ sel_idx, // [n_sel] or nullptr
                                             float* __restrict__ part_out,        // [32, split_k, 512]
                                             float* __restrict__ part_m,          // [32, split_k]
                                             float* __restrict__ part_l,          // [32, split_k]
                                             int n_sel,
                                             int split_k,
                                             float kq_scale) {
    const int h = blockIdx.x;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s_begin = sk * chunk;
    const int s_end = min(n_sel, s_begin + chunk);
    if (s_begin >= s_end) {
        if (tid == 0) {
            part_m[h * split_k + sk] = -1e30f;
            part_l[h * split_k + sk] = 0.0f;
        }
        return;
    }

    __shared__ float q_sh[576];
    for (int i = tid; i < 576; i += 256) q_sh[i] = Qcur[h * 576 + i];
    __syncthreads();

    // Thread tid handles output dims (2*tid, 2*tid+1) in [0..511] via 1 half2 load!
    // And for dot product over 576 dims = 288 half2:
    //   tid 0..255 reads half2[tid] (dims 0..511),
    //   tid 0..31 ALSO reads half2[256 + tid] (dims 512..575).
    const float q0 = q_sh[2 * tid];
    const float q1 = q_sh[2 * tid + 1];
    const float qr0 = (tid < 32) ? q_sh[512 + 2 * tid] : 0.0f;
    const float qr1 = (tid < 32) ? q_sh[512 + 2 * tid + 1] : 0.0f;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float dot_smem[8];

    for (int s = s_begin; s < s_end; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);

        const float2 kv = __half22float2(kr2[tid]);
        float partial = q0 * kv.x + q1 * kv.y;
        if (tid < 32) {
            const float2 kr = __half22float2(kr2[256 + tid]);
            partial += qr0 * kr.x + qr1 * kr.y;
        }

        for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
        if (lane == 0) dot_smem[warp] = partial;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? dot_smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[0] = v * kq_scale;
        }
        __syncthreads();
        const float logit = dot_smem[0];

        const float next_max = fmaxf(m_max, logit);
        const float alpha = expf(m_max - next_max);
        const float p = expf(logit - next_max);
        l_sum = l_sum * alpha + p;
        m_max = next_max;

        acc0 = acc0 * alpha + p * kv.x;
        acc1 = acc1 * alpha + p * kv.y;
    }

    float* po = part_out + ((size_t) h * split_k + sk) * 512;
    po[2 * tid] = acc0;
    po[2 * tid + 1] = acc1;
    if (tid == 0) {
        part_m[h * split_k + sk] = m_max;
        part_l[h * split_k + sk] = l_sum;
    }
}

// Grid: (n_head=32), Block: 256
__global__ void k_mla_sparse_attn_merge_f32(const float* __restrict__ part_out, // [32, split_k, 512]
                                            const float* __restrict__ part_m,   // [32, split_k]
                                            const float* __restrict__ part_l,   // [32, split_k]
                                            float* __restrict__ out,            // [32, 512]
                                            int split_k) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255

    __shared__ float s_w[64];
    __shared__ float s_inv_l;

    if (tid == 0) {
        float m_global = -1e30f;
        for (int sk = 0; sk < split_k; ++sk) {
            m_global = fmaxf(m_global, part_m[h * split_k + sk]);
        }
        float l_total = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            float l = part_l[h * split_k + sk];
            float w = (l > 0.0f) ? expf(part_m[h * split_k + sk] - m_global) : 0.0f;
            s_w[sk] = w;
            l_total += l * w;
        }
        s_inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float w = s_w[sk];
        if (w > 0.0f) {
            const float* po = part_out + ((size_t) h * split_k + sk) * 512;
            a0 += po[2 * tid] * w;
            a1 += po[2 * tid + 1] * w;
        }
    }
    const float inv_l = s_inv_l;
    float* oh = out + h * 512;
    oh[2 * tid] = a0 * inv_l;
    oh[2 * tid + 1] = a1 * inv_l;
}


// ==== Phase 5: Batched Prefill Kernels (V100 FP16 Tensor Core + Split-K + Batched __dp4a MoE) ====

// Phase 42b: Vectorized float4 + Register-Cached Batch RMSNorm (zero 2nd read of x!)
__global__ void k_rmsnorm_batch_f32(const float* __restrict__ x, // [T, dim]
                                    const float* __restrict__ w, // [dim]
                                    float* __restrict__ y,       // [T, dim]
                                    int dim,
                                    float eps) {
    const int t = blockIdx.x;
    const float* xt = x + (size_t) t * dim;
    float* yt = y + (size_t) t * dim;
    __shared__ float smem[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if ((dim & 3) == 0 && (dim >> 2) <= blockDim.x * 3) {
        const int n4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xt);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yt);
        float4 xr[3];
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * blockDim.x;
            if (i < n4) {
                const float4 v = __ldg(&x4[i]);
                xr[k] = v;
                sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) smem[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) smem[0] = rsqrtf(v / (float) dim + eps);
        }
        __syncthreads();
        const float inv = smem[0];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * blockDim.x;
            if (i < n4) {
                const float4 xv = xr[k];
                const float4 wv = __ldg(&w4[i]);
                y4[i] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                    xv.z * inv * wv.z, xv.w * inv * wv.w);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xt[i];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < dim; i += blockDim.x) yt[i] = xt[i] * inv * w[i];
}

// Phase 42b: Vectorized float4 + fast __expf Batch Gated-Norm Apply (128-bit coalesced HBM2!)
__global__ void k_gated_norm_apply_batch_f32(const float* __restrict__ norm_x,   // [T, dim]
                                             const float* __restrict__ gate_raw, // [T, dim]
                                             float* __restrict__ out,            // [T, dim]
                                             float* __restrict__ residual_add,   // optional [T, dim]
                                             int total,
                                             float post_scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = total >> 2;
    if (idx >= n4) return;
    const float4 nx = __ldg(reinterpret_cast<const float4*>(norm_x) + idx);
    const float4 gr = __ldg(reinterpret_cast<const float4*>(gate_raw) + idx);
    const float sc = 2.0f * post_scale;
    const float4 val = make_float4(
        nx.x * (sc / (1.0f + __expf(-gr.x))),
        nx.y * (sc / (1.0f + __expf(-gr.y))),
        nx.z * (sc / (1.0f + __expf(-gr.z))),
        nx.w * (sc / (1.0f + __expf(-gr.w))));
    if (residual_add) {
        float4* ra4 = reinterpret_cast<float4*>(residual_add);
        const float4 r0 = ra4[idx];
        const float4 res = make_float4(r0.x + val.x, r0.y + val.y, r0.z + val.z, r0.w + val.w);
        ra4[idx] = res;
        if (out && out != residual_add) reinterpret_cast<float4*>(out)[idx] = res;
    } else {
        reinterpret_cast<float4*>(out)[idx] = val;
    }
}

// Phase 44c: Prefill Fused gate_down[dim, 16] @ mid[T, 16] + Gated-Norm Apply (+ residual_add)
// 1 thread per contiguous dim (128 dims x 16 tokens per CTA): 100% coalesced norm_x/res/out + 16x gate_down reuse in regs!
// Eliminates cublasSgemm(gate_down) (128 calls) + 100% of pf_gn_raw HBM2 traffic (26.6 GB/10K)!
__global__ void __launch_bounds__(128, 4)
k_gated_norm_down_apply_batch_f32(const float* __restrict__ norm_x,    // [T, dim]
                                  const float* __restrict__ gate_down, // [dim, 16]
                                  const float* __restrict__ mid,       // [T, 16]
                                  float* __restrict__ out,             // [T, dim]
                                  float* __restrict__ residual_add,    // optional [T, dim]
                                  int T,
                                  int dim,
                                  float post_scale,
                                  __half* __restrict__ out_f16 = nullptr) {
    __shared__ float s_mid[16][16];
    const int tid = threadIdx.x; // 0..127
    const int d0  = blockIdx.x * 128;
    const int t0  = blockIdx.y * 16;

    // Load 16 tokens x 16 mid values = 256 floats (2 floats/thread)
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 128;
        const int tm  = idx >> 4;
        const int rm  = idx & 15;
        s_mid[tm][rm] = (t0 + tm < T) ? __ldg(mid + (size_t) (t0 + tm) * 16 + rm) : 0.0f;
    }
    __syncthreads();

    const int d = d0 + tid;
    if (d >= dim) return;

    const float4* gd4 = reinterpret_cast<const float4*>(gate_down + (size_t) d * 16);
    const float4 g0 = __ldg(&gd4[0]);
    const float4 g1 = __ldg(&gd4[1]);
    const float4 g2 = __ldg(&gd4[2]);
    const float4 g3 = __ldg(&gd4[3]);
    const float sc = 2.0f * post_scale;
    const int nt = min(16, T - t0);

    for (int dt = 0; dt < nt; ++dt) {
        const float* m = s_mid[dt];
        const float g = g0.x * m[0]  + g0.y * m[1]  + g0.z * m[2]  + g0.w * m[3]
                      + g1.x * m[4]  + g1.y * m[5]  + g1.z * m[6]  + g1.w * m[7]
                      + g2.x * m[8]  + g2.y * m[9]  + g2.z * m[10] + g2.w * m[11]
                      + g3.x * m[12] + g3.y * m[13] + g3.z * m[14] + g3.w * m[15];
        const size_t off = (size_t) (t0 + dt) * dim + d;
        const float val = __ldg(norm_x + off) * (sc / (1.0f + __expf(-g)));
        if (residual_add) {
            const float res = residual_add[off] + val;
            residual_add[off] = res;
            if (out && out != residual_add) out[off] = res;
            if (out_f16) out_f16[off] = __float2half_rn(res);
        } else {
            out[off] = val;
            if (out_f16) out_f16[off] = __float2half_rn(val);
        }
    }
}

// Phase 42c: Fused GDN Prefill Head RMSNorm + Sigmoid(z)*2 Gate (replaces k_rmsnorm_heads_f32 + k_mul_sigmoid_scale_f32!)
// Grid: T * h_v, Block: 128 threads (head_dim == 128)
__global__ void k_gdn_rmsnorm_gate_batch_f32(float* __restrict__ o,       // [T * h_v, 128] in-place
                                             const float* __restrict__ w, // [128]
                                             const float* __restrict__ z, // [T * h_v, 128]
                                             float eps,
                                             __half* __restrict__ out_f16 = nullptr) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    float* oh = o + (size_t) row * 128;
    const float x = oh[tid];
    float ss = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float smem[4];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 4) ? smem[tid] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    const float zv = __ldg(z + (size_t) row * 128 + tid);
    const float ov = (x * smem[0] * __ldg(w + tid)) * (2.0f / (1.0f + __expf(-zv)));
    if (out_f16) out_f16[(size_t) row * 128 + tid] = __float2half_rn(ov);
    else oh[tid] = ov;
}

__global__ void k_rope_yarn_batch_f32(float* __restrict__ x, // [T, n_heads, head_stride]
                                      int n_heads,
                                      int head_stride,
                                      int n_rot,
                                      int pos0,
                                      int neox_mode,
                                      float freq_base,
                                      float freq_scale,
                                      float ext_factor,
                                      float attn_factor,
                                      float corr_dim0,
                                      float corr_dim1) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int pair = threadIdx.x;
    if (pair >= n_rot / 2) return;

    const int pos = pos0 + t;
    const int i0 = 2 * pair;
    const float theta_extrap = (float) pos * powf(freq_base, -(float) i0 / (float) n_rot);
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float ramp_mix = yarn_ramp(corr_dim0, corr_dim1, i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= (1.0f + 0.1f * logf(1.0f / freq_scale));
    }
    const float c = cosf(theta) * mscale;
    const float s = sinf(theta) * mscale;

    float* xh = x + ((size_t) t * n_heads + h) * head_stride;
    int idx0 = neox_mode ? pair : i0;
    int idx1 = neox_mode ? (pair + n_rot / 2) : (i0 + 1);
    float v0 = xh[idx0];
    float v1 = xh[idx1];
    xh[idx0] = v0 * c - v1 * s;
    xh[idx1] = v0 * s + v1 * c;
}

__global__ void k_split_q_mla_batch_f32(const float* __restrict__ q_all, // [T, n_head, d_nope+d_rot]
                                        float* __restrict__ q_nope,      // [T, n_head, d_nope]
                                        float* __restrict__ q_pe,        // [T, n_head, d_rot]
                                        int n_head,
                                        int d_nope,
                                        int d_rot) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int d_tot = d_nope + d_rot;
    const float* src = q_all + ((size_t) t * n_head + h) * d_tot;
    for (int i = threadIdx.x; i < d_tot; i += blockDim.x) {
        if (i < d_nope) {
            q_nope[((size_t) t * n_head + h) * d_nope + i] = src[i];
        } else {
            q_pe[((size_t) t * n_head + h) * d_rot + (i - d_nope)] = src[i];
        }
    }
}

__global__ void k_split_kv_raw_batch_f32(const float* __restrict__ kv_raw, // [T, 576]
                                         float* __restrict__ kv_cmpr,      // [T, 512]
                                         float* __restrict__ k_pe,         // [T, 64]
                                         int kv_lora_rank,
                                         int n_rot) {
    const int t = blockIdx.x;
    const int dk = kv_lora_rank + n_rot;
    const float* src = kv_raw + (size_t) t * dk;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) {
        if (i < kv_lora_rank) kv_cmpr[(size_t) t * kv_lora_rank + i] = src[i];
        else k_pe[(size_t) t * n_rot + (i - kv_lora_rank)] = src[i];
    }
}

__global__ void k_store_kv_batch_f16(const float* __restrict__ kv_cmpr, // [T, 512]
                                     const float* __restrict__ k_pe,    // [T, 64]
                                     __half* __restrict__ k_cache,      // [max_ctx, 576]
                                     int pos0,
                                     int kv_lora_rank,
                                     int n_rot) {
    const int t = blockIdx.x;
    const int dk = kv_lora_rank + n_rot;
    __half* dst = k_cache + (size_t) (pos0 + t) * dk;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) {
        float v = (i < kv_lora_rank) ? kv_cmpr[(size_t) t * kv_lora_rank + i] : k_pe[(size_t) t * n_rot + (i - kv_lora_rank)];
        dst[i] = __float2half_rn(v);
    }
}

// Batched Q5_0 K_b absorb + Qcur concat: Grid (512/4, 32, T), Block 128
__global__ void k_mla_kb_absorb_concat_batch_q5_0_f32(const uint8_t* __restrict__ k_b,
                                                      const float* __restrict__ q_nope, // [T, 32, 128]
                                                      const float* __restrict__ q_pe,   // [T, 32, 64]
                                                      float* __restrict__ Qcur,         // [T, 32, 576]
                                                      size_t k_b_head_bytes) {
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    __shared__ float s_q[128];
    if (threadIdx.x < 128) s_q[threadIdx.x] = q_nope[((size_t) t * 32 + h) * 128 + threadIdx.x];
    if (blockIdx.x == 0 && threadIdx.x < 64) {
        Qcur[((size_t) t * 32 + h) * 576 + 512 + threadIdx.x] = q_pe[((size_t) t * 32 + h) * 64 + threadIdx.x];
    }
    __syncthreads();
    if (row >= 512) return;

    const uint8_t* row_ptr = k_b + (size_t) h * k_b_head_bytes + (size_t) row * (4 * 22);
    const int b_half = lane >> 4;
    const int j = lane & 15;
    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int b = pass * 2 + b_half;
        const uint8_t* blk = row_ptr + b * 22;
        const float d = h2f_u8(blk);
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) |
                            ((uint32_t) blk[4] << 16) | ((uint32_t) blk[5] << 24);
        const uint8_t qs = blk[6 + j];
        const int xh0 = ((qh >> j) << 4) & 0x10;
        const int xh1 = (qh >> (j + 12)) & 0x10;
        const float w0 = (float) (((qs & 0x0F) | xh0) - 16) * d;
        const float w1 = (float) (((qs >> 4)   | xh1) - 16) * d;
        acc += w0 * s_q[b * 32 + j] + w1 * s_q[b * 32 + j + 16];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) Qcur[((size_t) t * 32 + h) * 576 + row] = acc;
}

// Batched Q4_K V_b projection + sigmoid gate: Grid (128/4, 32, T), Block 128
__global__ void k_mla_vb_gate_batch_q4_k_f32(const uint8_t* __restrict__ v_b,
                                             const float* __restrict__ mla_ctx,  // [T, 32, 512]
                                             const float* __restrict__ mla_gate, // [T, 32, 128]
                                             float* __restrict__ mla_vout,       // [T, 32, 128]
                                             size_t v_b_head_bytes) {
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;

    __shared__ float s_ctx[512];
    for (int i = threadIdx.x; i < 512; i += 128) s_ctx[i] = mla_ctx[((size_t) t * 32 + h) * 512 + i];
    __syncthreads();
    if (row >= 128) return;

    const uint8_t* row_ptr = v_b + (size_t) h * v_b_head_bytes + (size_t) row * (2 * 144);
    const float val = dot_q4k_row_warp(row_ptr, s_ctx, 2, lane);
    if (lane == 0) {
        const size_t idx = ((size_t) t * 32 + h) * 128 + row;
        mla_vout[idx] = val / (1.0f + expf(-mla_gate[idx]));
    }
}

// Batched Q8_1 quantization: 1 warp per 32-element block, Grid: T * (n_in / 32), Block: 32
__global__ void k_quantize_q8_1_batch_f32(const float* __restrict__ x, // [T, n_in]
                                          Q81BlockDev* __restrict__ out,
                                          int total_blocks) {
    const int blk = blockIdx.x;
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x; // 0..31
    const float v = x[(size_t) blk * 32 + lane];

    float amax = fabsf(v);
    float sum = v;
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum  += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    out[blk].qs[lane] = (int8_t) __float2int_rn(v * inv_d);
    if (lane == 0) {
        out[blk].ds = __floats2half2_rn(d, sum);
    }
}

// Batched MoE Sigmoid Top-K: Grid T, Block 256
__global__ void k_moe_sigmoid_topk_batch_f32(const float* __restrict__ logits,     // [T, n_expert]
                                             const float* __restrict__ exp_probs_b,
                                             int32_t* __restrict__ out_ids,        // [T, top_k]
                                             float* __restrict__ out_weights,      // [T, top_k]
                                             int n_expert,
                                             int top_k,
                                             float weights_scale) {
    const int t = blockIdx.x;
    const float* lt = logits + (size_t) t * n_expert;
    int32_t* id_t = out_ids + (size_t) t * top_k;
    float* w_t = out_weights + (size_t) t * top_k;

    __shared__ float s_probs[256];
    __shared__ float s_scores[256];
    const int tid = threadIdx.x;
    if (tid < n_expert) {
        float p = 1.0f / (1.0f + expf(-lt[tid]));
        s_probs[tid] = p;
        s_scores[tid] = p + (exp_probs_b ? exp_probs_b[tid] : 0.0f);
    }
    __syncthreads();
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_i = 0;
            float best_s = -1e30f;
            for (int i = 0; i < n_expert; ++i) {
                if (s_scores[i] > best_s) { best_s = s_scores[i]; best_i = i; }
            }
            id_t[k] = best_i;
            w_t[k] = s_probs[best_i];
            wsum += s_probs[best_i];
            s_scores[best_i] = -1e30f;
        }
        const float inv = weights_scale / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) w_t[k] *= inv;
    }
}

// Batched __dp4a MoE Gate+Up+SwiGLU: Grid (n_ff_exp/4, top_k, T), Block 128
__global__ void k_moe_q4k_gate_up_swiglu_dp4a_batch_f32(const uint8_t* __restrict__ gate_exps,
                                                        const uint8_t* __restrict__ up_exps,
                                                        const Q81BlockDev* __restrict__ x_q8_1, // [T, n_in/32]
                                                        const int32_t* __restrict__ moe_ids,    // [T, top_k]
                                                        float* __restrict__ act_out,            // [T, top_k, n_ff_exp]
                                                        int n_in,
                                                        int n_ff_exp,
                                                        int top_k,
                                                        size_t exp_bytes,
                                                        float clamp_limit) {
    const int t = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_ff_exp) return;

    const int eid = moe_ids[(size_t) t * top_k + k_slot];
    const int n_blocks = n_in / 256;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const uint8_t* wg_row = gate_exps + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
    const uint8_t* wu_row = up_exps   + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
    const Q81BlockDev* xq = x_q8_1 + (size_t) t * (n_in / 32);

    const float g_val = dot_q4k_q81_warp(wg_row, xq, n_blocks, lane);
    const float u_val = dot_q4k_q81_warp(wu_row, xq, n_blocks, lane);

    if (lane == 0) {
        float g = fminf(g_val, clamp_limit);
        float u = fmaxf(-clamp_limit, fminf(clamp_limit, u_val));
        act_out[((size_t) t * top_k + k_slot) * n_ff_exp + row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Batched __dp4a MoE Down + Combine + Shared Add: Grid (n_embd/4, T), Block 128
template <int QTYPE>
__global__ void k_moe_down_combine_dp4a_batch_f32(const uint8_t* __restrict__ down_exps,
                                                  const Q81BlockDev* __restrict__ act_q8_1, // [T, top_k, n_ff_exp/32]
                                                  const int32_t* __restrict__ moe_ids,      // [T, top_k]
                                                  const float* __restrict__ moe_w,          // [T, top_k]
                                                  const float* __restrict__ shared_out,     // [T, n_embd]
                                                  float* __restrict__ out,                  // [T, n_embd]
                                                  int n_ff_exp,
                                                  int n_embd,
                                                  int top_k,
                                                  size_t exp_bytes) {
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_embd) return;

    const int n_blocks = n_ff_exp / 256;
    constexpr size_t blk_bytes = (QTYPE == 12) ? 144 : 210;
    const size_t row_bytes = (size_t) n_blocks * blk_bytes;
    const int q8_per_exp = n_ff_exp / 32;
    const Q81BlockDev* aq_t = act_q8_1 + (size_t) t * top_k * q8_per_exp;
    const int32_t* id_t = moe_ids + (size_t) t * top_k;
    const float* w_t = moe_w + (size_t) t * top_k;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int eid = id_t[k];
        const float w = w_t[k];
        const uint8_t* wd_row = down_exps + (size_t) eid * exp_bytes + (size_t) row * row_bytes;
        const float val = (QTYPE == 12)
            ? dot_q4k_q81_warp(wd_row, aq_t + k * q8_per_exp, n_blocks, lane)
            : dot_q6k_q81_warp(wd_row, aq_t + k * q8_per_exp, n_blocks, lane);
        if (lane == 0) total += val * w;
    }
    if (lane == 0) {
        const size_t idx = (size_t) t * n_embd + row;
        out[idx] = total + (shared_out ? shared_out[idx] : 0.0f);
    }
}


// ==== Phase 6: High-Throughput Batched Prefill Kernels (GDN multi-step + Batched Indexer/MLA + Grouped MoE) ====

// 1. Batched Conv1D (d_conv=4) + SiLU over T tokens in 1 launch (1 thread per channel!)
// conv_state: [3, conv_channels], qkv_in: [T, conv_channels], conv_out: [T, conv_channels]
__global__ void k_ssm_conv1d_silu_batch_f32(float* __restrict__ conv_state,
                                            const float* __restrict__ qkv_in,
                                            const float* __restrict__ w_conv,
                                            float* __restrict__ conv_out,
                                            int conv_channels,
                                            int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_channels) return;

    float s0 = conv_state[0 * conv_channels + c];
    float s1 = conv_state[1 * conv_channels + c];
    float s2 = conv_state[2 * conv_channels + c];
    const float* wc = w_conv + c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];

    for (int t = 0; t < T; ++t) {
        const float s3 = qkv_in[(size_t) t * conv_channels + c];
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        conv_out[(size_t) t * conv_channels + c] = acc / (1.0f + expf(-acc));
        s0 = s1; s1 = s2; s2 = s3;
    }
    conv_state[0 * conv_channels + c] = s0;
    conv_state[1 * conv_channels + c] = s1;
    conv_state[2 * conv_channels + c] = s2;
}

// 2. Batched GDN alpha/beta over T tokens: Grid T, Block 32
__global__ void k_gdn_alpha_beta_batch_f32(const float* __restrict__ alpha_in, // [T, 32]
                                           const float* __restrict__ beta_in,  // [T, 32]
                                           const float* __restrict__ dt_bias,  // [32]
                                           const float* __restrict__ ssm_a,    // [32]
                                           float* __restrict__ gate_out,       // [T, 32]
                                           float* __restrict__ beta_out,       // [T, 32]
                                           int n_v_heads) {
    const int t = blockIdx.x;
    const int h = threadIdx.x;
    if (h >= n_v_heads) return;
    const size_t idx = (size_t) t * n_v_heads + h;
    float b = beta_in[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
    float a = alpha_in[idx] + dt_bias[h];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = ssm_a[h] * sp;
}

// 3. Batched GDN Q/K L2Norm in-place on conv_out [T, conv_channels]
// Grid: (n_k_heads * 2, T), Block: 128 (blockIdx.x < n_k_heads => Q, else => K)
__global__ void k_gdn_qk_l2norm_batch_f32(float* __restrict__ conv_out,
                                          int conv_channels,
                                          int n_k_heads,
                                          int head_dim,
                                          float eps) {
    const int t = blockIdx.y;
    const int h = blockIdx.x; // 0 .. 2*n_k_heads - 1
    const int tid = threadIdx.x;
    float* xh = conv_out + (size_t) t * conv_channels + (size_t) h * head_dim;

    float sum = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float smem[4];
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 4) ? smem[tid] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = rsqrtf(fmaxf(v, eps * eps));
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < head_dim; i += blockDim.x) xh[i] *= inv;
}

// 4. Register-resident Multi-Token GDN Recurrence (loads state ONCE, runs all T tokens in registers, stores ONCE!)
// Matches Strata native_gdn state layout: state[(i * h_v + head) * 128 + col]
// Uses GigaChat4 repeat-interleave head mapping: qk_head = head / (h_v / h_k) directly (no repeat buffer needed!)
// Grid: (h_v=32, 1, 128/4=32) = 1024 blocks, Block: (32, 4) = 128 threads
__global__ void __launch_bounds__(128, 2)
k_gdn_step_multi_f32(float* __restrict__ state,          // [128, h_v, 128]
                     const float* __restrict__ conv_out, // [T, conv_channels] (q | k | v)
                     const float* __restrict__ gate,     // [T, h_v]
                     const float* __restrict__ beta,     // [T, h_v]
                     float* __restrict__ output,         // [T, h_v * 128]
                     int conv_channels,
                     int h_k,
                     int h_v,
                     int T,
                     float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;               // 0..31
    const int col  = blockIdx.z * 4 + threadIdx.y; // 0..127
    const int qk_head = head / (h_v / h_k);     // repeat-interleave!
    const int key_dim = h_k * 128;

    float s_shard[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        s_shard[r] = state[((size_t) head * 128 + col) * 128 + i];
    }

    for (int t = 0; t < T; ++t) {
        const float* row = conv_out + (size_t) t * conv_channels;
        const float* q = row + qk_head * 128;
        const float* k = row + key_dim + qk_head * 128;
        const float* v = row + 2 * key_dim + head * 128;

        const float g_val = expf(gate[(size_t) t * h_v + head]);
        const float b_val = beta[(size_t) t * h_v + head];

        float k_reg[4], q_reg[4];
        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            k_reg[r] = k[i];
            q_reg[r] = q[i];
            kv_shard += s_shard[r] * k_reg[r];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) kv_shard += __shfl_xor_sync(0xffffffffu, kv_shard, off);

        const float delta_col = (v[col] - g_val * kv_shard) * b_val;
        float attn_partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) attn_partial += __shfl_xor_sync(0xffffffffu, attn_partial, off);

        if (lane == 0) {
            output[((size_t) t * h_v + head) * 128 + col] = attn_partial * scale;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        state[((size_t) head * 128 + col) * 128 + i] = s_shard[r];
    }
}

// 5. Batched Causal Indexer ReLU Weighted Sum:
// dots_f32 is col-major [64, sub_T, seq_end] => row-major [seq_end, sub_T, 64]
//Wait: cuBLAS C = A^T * B with A=iq_f16 [128, sub_T*64], B=ik_cache [128, seq_end]
// => C col-major [sub_T*64, seq_end] == row-major [seq_end, sub_T, 64]
// Output scores: [sub_T, seq_end] with causal mask (k_pos > pos0 + t => -1e30f)
__global__ void k_indexer_relu_wsum_causal_batch_f32(const float* __restrict__ dots, // [seq_end, sub_T, 64]
                                                     const float* __restrict__ iw,   // [sub_T, 64]
                                                     float* __restrict__ scores,     // [sub_T, seq_end]
                                                     int seq_end,
                                                     int sub_T,
                                                     int pos0,
                                                     int n_idx_head) {
    const int k_pos = blockIdx.x * blockDim.y + threadIdx.y;
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 32
    if (k_pos >= seq_end || t >= sub_T) return;

    if (k_pos > pos0 + t) {
        if (lane == 0) scores[(size_t) t * seq_end + k_pos] = -1e30f;
        return;
    }
    const float* drow = dots + ((size_t) k_pos * sub_T + t) * n_idx_head;
    const float* wt = iw + (size_t) t * n_idx_head;
    float sum = 0.0f;
    for (int h = lane; h < n_idx_head; h += 32) {
        float v = drow[h];
        if (v > 0.0f) sum += wt[h] * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) scores[(size_t) t * seq_end + k_pos] = sum;
}

// 6. Batched Sparse/Causal MLA Attention for Prefill: Grid (n_head=32, sub_T), Block 256!
// Saturates V100 80 SMs completely (32 * 32 = 1024 blocks) with ZERO merge kernel!
__global__ void k_mla_sparse_attn_batch_f16(const float* __restrict__ Qcur,      // [sub_T, 32, 576]
                                            const __half* __restrict__ k_cache,  // [max_ctx, 576]
                                            const int32_t* __restrict__ sel_idx, // [sub_T, top_k] or nullptr (causal)
                                            float* __restrict__ out,             // [sub_T, 32, 512]
                                            int pos0,
                                            int top_k,
                                            float kq_scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = pos0 + t + 1;
    const bool use_sel = (sel_idx != nullptr && seq_len > top_k);
    const int n_sel = use_sel ? top_k : seq_len;
    const int32_t* sel_t = use_sel ? (sel_idx + (size_t) t * top_k) : nullptr;

    __shared__ float q_sh[576];
    const float* qt = Qcur + ((size_t) t * 32 + h) * 576;
    for (int i = tid; i < 576; i += 256) q_sh[i] = qt[i];
    __syncthreads();

    const float q0 = q_sh[2 * tid];
    const float q1 = q_sh[2 * tid + 1];
    const float qr0 = (tid < 32) ? q_sh[512 + 2 * tid] : 0.0f;
    const float qr1 = (tid < 32) ? q_sh[512 + 2 * tid + 1] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;
    __shared__ float dot_smem[8];

    for (int s = 0; s < n_sel; ++s) {
        const int pos = sel_t ? sel_t[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);
        const float2 kv = __half22float2(kr2[tid]);
        float partial = q0 * kv.x + q1 * kv.y;
        if (tid < 32) {
            const float2 kr = __half22float2(kr2[256 + tid]);
            partial += qr0 * kr.x + qr1 * kr.y;
        }
        for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
        if (lane == 0) dot_smem[warp] = partial;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? dot_smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[0] = v * kq_scale;
        }
        __syncthreads();
        const float logit = dot_smem[0];

        const float next_max = fmaxf(m_max, logit);
        const float alpha = expf(m_max - next_max);
        const float p = expf(logit - next_max);
        l_sum = l_sum * alpha + p;
        m_max = next_max;
        acc0 = acc0 * alpha + p * kv.x;
        acc1 = acc1 * alpha + p * kv.y;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* oh = out + ((size_t) t * 32 + h) * 512;
    oh[2 * tid] = acc0 * inv_l;
    oh[2 * tid + 1] = acc1 * inv_l;
}

// 7. Grouped Tensor-Core MoE helpers: gather tokens -> FP16, SwiGLU-clamp -> FP16, weighted scatter-add
__global__ void k_gather_rows_f32_to_f16(const float* __restrict__ src,   // [T, dim]
                                         const int32_t* __restrict__ idx, // [M]
                                         __half* __restrict__ dst,        // [M, dim]
                                         int M,
                                         int dim) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= dim) return;
    dst[(size_t) m * dim + i] = __float2half_rn(src[(size_t) idx[m] * dim + i]);
}

__global__ void k_swiglu_clamp_to_f16(const float* __restrict__ gate,
                                      const float* __restrict__ up,
                                      __half* __restrict__ out_f16,
                                      int total,
                                      float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = fminf(gate[i], limit);
    float u = fmaxf(-limit, fminf(limit, up[i]));
    out_f16[i] = __float2half_rn((g / (1.0f + expf(-g))) * u);
}

__global__ void k_scatter_add_weighted_f32(const float* __restrict__ src,     // [M, dim]
                                           const int32_t* __restrict__ idx,   // [M]
                                           const float* __restrict__ weights, // [M]
                                           float* __restrict__ dst,           // [T, dim]
                                           int M,
                                           int dim) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= dim) return;
    atomicAdd(&dst[(size_t) idx[m] * dim + i], src[(size_t) m * dim + i] * weights[m]);
}


// 8. GPU Token-Expert Grouping for Grouped Tensor-Core MoE (1 block, 256 threads)
__global__ void k_moe_group_tokens_gpu(const int32_t* __restrict__ moe_ids, // [T, top_k]
                                       const float* __restrict__ moe_w,     // [T, top_k]
                                       int32_t* __restrict__ exp_off,       // [n_exp + 1]
                                       int32_t* __restrict__ exp_tok,       // [T * top_k]
                                       float* __restrict__ exp_w,           // [T * top_k]
                                       int T,
                                       int top_k,
                                       int n_exp) {
    __shared__ int32_t cnt[256];
    __shared__ int32_t cur[256];
    const int tid = threadIdx.x;
    if (tid < 256) { cnt[tid] = 0; cur[tid] = 0; }
    __syncthreads();

    const int total = T * top_k;
    for (int i = tid; i < total; i += blockDim.x) {
        int e = moe_ids[i];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < n_exp; ++e) {
            exp_off[e] = sum;
            cur[e] = sum;
            sum += cnt[e];
        }
        exp_off[n_exp] = sum;
    }
    __syncthreads();

    for (int i = tid; i < total; i += blockDim.x) {
        int e = moe_ids[i];
        if (e >= 0 && e < n_exp) {
            int pos = atomicAdd(&cur[e], 1);
            exp_tok[pos] = i / top_k;
            exp_w[pos] = moe_w[i];
        }
    }
}


// ==================== Phase 7: Ultra-Fast Tensor-Core Prefill Kernels ====================

// 1. Batch-parallel 4-pass 8-bit GPU Radix Select (sub_T tokens in parallel!)
__global__ void k_radix_init_batch(RadixTopKState* st_arr, int k) {
    RadixTopKState* st = &st_arr[blockIdx.x];
    if (threadIdx.x < 256) st->hist[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
        st->prefix = 0;
        st->mask = 0;
        st->remaining = k;
        st->out_count = 0;
    }
}

__global__ void k_radix_hist_batch(const float* __restrict__ scores_all, // [sub_T, seq_end]
                                   int seq_end,
                                   int pos0,
                                   int shift,
                                   RadixTopKState* st_arr) {
    const int t = blockIdx.y;
    const int seq_len = pos0 + t + 1;
    RadixTopKState* st = &st_arr[t];
    const float* scores = scores_all + (size_t) t * seq_end;

    __shared__ uint32_t sh[256];
    const int tid = threadIdx.x;
    if (tid < 256) sh[tid] = 0;
    __syncthreads();

    const uint32_t prefix = st->prefix;
    const uint32_t mask = st->mask;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < seq_len; i += stride) {
        uint32_t o = f32_to_ord(scores[i]);
        if ((o & mask) == prefix) {
            uint32_t bin = (o >> shift) & 0xFFu;
            atomicAdd(&sh[bin], 1u);
        }
    }
    __syncthreads();
    if (tid < 256 && sh[tid] > 0) {
        atomicAdd(&st->hist[tid], sh[tid]);
    }
}

__global__ void k_radix_pick_bin_batch(int shift, RadixTopKState* st_arr) {
    if (threadIdx.x != 0) return;
    RadixTopKState* st = &st_arr[blockIdx.x];
    int rem = st->remaining;
    uint32_t chosen = 0;
    for (int b = 255; b >= 0; --b) {
        int c = (int) st->hist[b];
        if (rem <= c) {
            chosen = (uint32_t) b;
            break;
        }
        rem -= c;
    }
    st->prefix |= (chosen << shift);
    st->mask |= (0xFFu << shift);
    st->remaining = rem;
    for (int b = 0; b < 256; ++b) st->hist[b] = 0;
}

__global__ void k_radix_emit_gt_batch(const float* __restrict__ scores_all,
                                      int seq_end,
                                      int pos0,
                                      int k,
                                      RadixTopKState* st_arr,
                                      int32_t* __restrict__ sel_all) {
    const int t = blockIdx.y;
    const int seq_len = pos0 + t + 1;
    RadixTopKState* st = &st_arr[t];
    const float* scores = scores_all + (size_t) t * seq_end;
    int32_t* sel_idx = sel_all + (size_t) t * k;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) > thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

__global__ void k_radix_emit_eq_batch(const float* __restrict__ scores_all,
                                      int seq_end,
                                      int pos0,
                                      int k,
                                      RadixTopKState* st_arr,
                                      int32_t* __restrict__ sel_all) {
    const int t = blockIdx.y;
    const int seq_len = pos0 + t + 1;
    RadixTopKState* st = &st_arr[t];
    const float* scores = scores_all + (size_t) t * seq_end;
    int32_t* sel_idx = sel_all + (size_t) t * k;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) == thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

// 2. Vectorized int4 (128-bit) Sparse KV Gather: kv_cache [max_ctx, 576] -> gathered [sub_T, top_k, 576]
// 576 halfs = 1152 bytes = 72 int4s. Grid (top_k, sub_T), Block 128
__global__ void k_gather_kv_sparse_f16(const __half* __restrict__ kv_cache,
                                       const int32_t* __restrict__ sel_idx, // [sub_T, top_k]
                                       __half* __restrict__ gathered,       // [sub_T, top_k, 576]
                                       int top_k) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid >= 72) return;
    const int pos = sel_idx[(size_t) t * top_k + s];
    const int4* src = reinterpret_cast<const int4*>(kv_cache + (size_t) pos * 576);
    int4* dst = reinterpret_cast<int4*>(gathered + ((size_t) t * top_k + s) * 576);
    dst[tid] = src[tid];
}

// 3. Batched MLA Softmax (FP32 scores -> FP16 probs): Grid (n_head=32, sub_T), Block 256
// scores & probs: [sub_T, n_head, stride_k]
__global__ void k_mla_softmax_to_f16(const float* __restrict__ scores,
                                     __half* __restrict__ probs_f16,
                                     int stride_k,
                                     int pos0,
                                     int causal,
                                     float kq_scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int valid_k = causal ? (pos0 + t + 1) : stride_k;
    const float* s_row = scores + ((size_t) t * gridDim.x + h) * stride_k;
    __half* p_row = probs_f16 + ((size_t) t * gridDim.x + h) * stride_k;

    float local_max = -1e30f;
    for (int k = tid; k < valid_k; k += blockDim.x) {
        local_max = fmaxf(local_max, s_row[k] * kq_scale);
    }
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : -1e30f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) smem[0] = v;
    }
    __syncthreads();
    const float m_max = smem[0];

    float local_sum = 0.0f;
    for (int k = tid; k < valid_k; k += blockDim.x) {
        local_sum += expf(s_row[k] * kq_scale - m_max);
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    const float inv_l = smem[0];

    for (int k = tid; k < stride_k; k += blockDim.x) {
        float p = (k < valid_k) ? (expf(s_row[k] * kq_scale - m_max) * inv_l) : 0.0f;
        p_row[k] = __float2half_rn(p);
    }
}

// 4. Transpose [T, H, D] f32 -> [H, T, D] f16 for Batched Tensor-Core K_b / V_b
__global__ void k_transpose_th_to_ht_f32_to_f16(const float* __restrict__ src, // [T, H, D]
                                                __half* __restrict__ dst,      // [H, T, D]
                                                int T, int H, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = T * H * D;
    if (idx >= tot) return;
    const int d = idx % D;
    const int tmp = idx / D;
    const int h = tmp % H;
    const int t = tmp / H;
    dst[((size_t) h * T + t) * D + d] = __float2half_rn(src[idx]);
}

// 5. Merge absorbed Q [H, T, 512] + Q_pe [T, H, 64] -> Qcur [T, H, 576]
__global__ void k_concat_qcur_ht_to_th_f32(const float* __restrict__ q_abs, // [H, T, 512]
                                           const float* __restrict__ q_pe,  // [T, H, 64]
                                           float* __restrict__ Qcur,        // [T, H, 576]
                                           int T, int H) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 256
    float* dst = Qcur + ((size_t) t * H + h) * 576;
    const float* src_abs = q_abs + ((size_t) h * T + t) * 512;
    const float* src_pe  = q_pe  + ((size_t) t * H + h) * 64;
    dst[tid] = src_abs[tid];
    dst[tid + 256] = src_abs[tid + 256];
    if (tid < 64) dst[512 + tid] = src_pe[tid];
}

// 6. Transpose V_b out [H, T, 128] + apply sigmoid gate [T, H, 128] -> [T, H, 128]
__global__ void k_vb_gate_ht_to_th_f32(const float* __restrict__ vb_ht, // [H, T, 128]
                                       const float* __restrict__ gate,  // [T, H, 128]
                                       float* __restrict__ out_th,      // [T, H, 128]
                                       int T, int H) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 128
    const size_t th_idx = ((size_t) t * H + h) * 128 + d;
    const float v = vb_ht[((size_t) h * T + t) * 128 + d];
    const float g = gate[th_idx];
    out_th[th_idx] = v / (1.0f + expf(-g));
}


// ==================== Phase 8: 3,000+ tok/s Prefill Ultra-Kernels ====================

// 1. Shared-memory tiled 8-col Register-Resident Multi-Token GDN (8x less Q/K HBM traffic + __expf)
// Grid: (h_v=32, 1, 16), Block: (32, 8) = 256 threads
__global__ void __launch_bounds__(256, 2)
k_gdn_step_multi_fast_f32(float* __restrict__ state,          // [128, h_v, 128]
                          const float* __restrict__ conv_out, // [T, conv_channels]
                          const float* __restrict__ gate,     // [T, h_v]
                          const float* __restrict__ beta,     // [T, h_v]
                          float* __restrict__ output,         // [T, h_v * 128]
                          int conv_channels,
                          int h_k,
                          int h_v,
                          int T,
                          float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;               // 0..31
    const int wy   = threadIdx.y;               // 0..7
    const int tid  = wy * 32 + lane;            // 0..255
    const int col  = blockIdx.z * 8 + wy;       // 0..127
    const int qk_head = head / (h_v / h_k);
    const int key_dim = h_k * 128;

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];

    float s_shard[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        s_shard[r] = state[((size_t) i * h_v + head) * 128 + col];
    }

    for (int t = 0; t < T; ++t) {
        const float* row = conv_out + (size_t) t * conv_channels;
        if (tid < 128) {
            sh_q[tid] = row[qk_head * 128 + tid];
        } else {
            sh_k[tid - 128] = row[key_dim + qk_head * 128 + (tid - 128)];
        }
        __syncthreads();

        const float g_val = __expf(gate[(size_t) t * h_v + head]);
        const float b_val = beta[(size_t) t * h_v + head];
        const float v_col = row[2 * key_dim + head * 128 + col];

        float k_reg[4], q_reg[4];
        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            k_reg[r] = sh_k[i];
            q_reg[r] = sh_q[i];
            kv_shard += s_shard[r] * k_reg[r];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) kv_shard += __shfl_xor_sync(0xffffffffu, kv_shard, off);

        const float delta_col = (v_col - g_val * kv_shard) * b_val;
        float attn_partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) attn_partial += __shfl_xor_sync(0xffffffffu, attn_partial, off);

        if (lane == 0) {
            output[((size_t) t * h_v + head) * 128 + col] = attn_partial * scale;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        state[((size_t) i * h_v + head) * 128 + col] = s_shard[r];
    }
}

// 2. Zero-idle 4-row vectorized int4 Sparse KV Gather: Grid ((top_k+3)/4, sub_T), Block 288 (9 warps, 0% idle)
__global__ void k_gather_kv_sparse_f16_fast(const __half* __restrict__ kv_cache,
                                            const int32_t* __restrict__ sel_idx, // [sub_T, top_k]
                                            __half* __restrict__ gathered,       // [sub_T, top_k, 576]
                                            int top_k) {
    const int tid = threadIdx.x;
    const int row_l = tid / 72;
    const int vec   = tid - row_l * 72;
    const int s = blockIdx.x * 4 + row_l;
    const int t = blockIdx.y;
    if (s >= top_k) return;
    const int pos = sel_idx[(size_t) t * top_k + s];
    const int4* src = reinterpret_cast<const int4*>(kv_cache + (size_t) pos * 576);
    int4* dst = reinterpret_cast<int4*>(gathered + ((size_t) t * top_k + s) * 576);
    dst[vec] = src[vec];
}

// 3. Register-cached 1-pass MLA Softmax (stride_k <= 2048): 1 HBM read, 1 __expf!
// Grid (n_head=32, sub_T), Block 256
__global__ void k_mla_softmax_to_f16_fast(const float* __restrict__ scores,
                                          __half* __restrict__ probs_f16,
                                          int stride_k,
                                          int pos0,
                                          int causal,
                                          float kq_scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int valid_k = causal ? (pos0 + t + 1) : stride_k;
    const float* s_row = scores + ((size_t) t * gridDim.x + h) * stride_k;
    __half* p_row = probs_f16 + ((size_t) t * gridDim.x + h) * stride_k;

    float r[8];
    float local_max = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k = tid + j * 256;
        if (k < valid_k) {
            float v = s_row[k] * kq_scale;
            r[j] = v;
            local_max = fmaxf(local_max, v);
        } else {
            r[j] = -1e30f;
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : -1e30f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) smem[0] = v;
    }
    __syncthreads();
    const float m_max = smem[0];

    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k = tid + j * 256;
        if (k < valid_k) {
            float e = __expf(r[j] - m_max);
            r[j] = e;
            local_sum += e;
        } else {
            r[j] = 0.0f;
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    const float inv_l = smem[0];

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k = tid + j * 256;
        if (k < stride_k) {
            p_row[k] = __float2half_rn(r[j] * inv_l);
        }
    }
}

// 4. Exact 3-Pass 11+11+10-bit Batch Radix Top-K (2048 bins in 8 KB smem, parallel pick!)
struct Radix2KState {
    uint32_t hist[2048];
    uint32_t prefix;
    uint32_t mask;
    int32_t remaining;
    uint32_t out_count;
};

__global__ void k_radix2k_init_batch(Radix2KState* st_arr, int k) {
    Radix2KState* st = &st_arr[blockIdx.x];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) st->hist[i] = 0;
    if (threadIdx.x == 0) {
        st->prefix = 0;
        st->mask = 0;
        st->remaining = k;
        st->out_count = 0;
    }
}

__global__ void k_radix2k_hist_batch(const float* __restrict__ scores_all,
                                     int seq_end,
                                     int pos0,
                                     int shift,
                                     uint32_t bin_mask,
                                     Radix2KState* st_arr) {
    const int t = blockIdx.y;
    const int seq_len = pos0 + t + 1;
    Radix2KState* st = &st_arr[t];
    const float* scores = scores_all + (size_t) t * seq_end;

    __shared__ uint32_t sh[2048];
    const int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += blockDim.x) sh[i] = 0;
    __syncthreads();

    const uint32_t prefix = st->prefix;
    const uint32_t mask = st->mask;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < seq_len; i += stride) {
        uint32_t o = f32_to_ord(scores[i]);
        if ((o & mask) == prefix) {
            uint32_t bin = (o >> shift) & bin_mask;
            atomicAdd(&sh[bin], 1u);
        }
    }
    __syncthreads();
    for (int i = tid; i < 2048; i += blockDim.x) {
        uint32_t c = sh[i];
        if (c > 0) atomicAdd(&st->hist[i], c);
    }
}

// Parallel 256-thread pick over n_bins (2048 or 1024)
__global__ void k_radix2k_pick_batch(int shift, uint32_t bin_mask, int n_bins, Radix2KState* st_arr) {
    Radix2KState* st = &st_arr[blockIdx.x];
    const int tid = threadIdx.x; // 256
    __shared__ uint32_t grp_sum[256];
    const int per_t = n_bins / 256; // 8 or 4
    // Reverse order (high bin -> low bin): group g covers bins [n_bins - 1 - g*per_t .. n_bins - (g+1)*per_t]
    uint32_t s = 0;
    for (int j = 0; j < per_t; ++j) {
        int b = n_bins - 1 - (tid * per_t + j);
        s += st->hist[b];
    }
    grp_sum[tid] = s;
    __syncthreads();

    if (tid == 0) {
        int rem = st->remaining;
        int chosen_g = 255;
        for (int g = 0; g < 256; ++g) {
            int c = (int) grp_sum[g];
            if (rem <= c) {
                chosen_g = g;
                break;
            }
            rem -= c;
        }
        uint32_t chosen = 0;
        for (int j = 0; j < per_t; ++j) {
            int b = n_bins - 1 - (chosen_g * per_t + j);
            int c = (int) st->hist[b];
            if (rem <= c) {
                chosen = (uint32_t) b;
                break;
            }
            rem -= c;
        }
        st->prefix |= (chosen << shift);
        st->mask |= (bin_mask << shift);
        st->remaining = rem;
    }
    __syncthreads();
    for (int i = tid; i < n_bins; i += 256) st->hist[i] = 0;
}

__global__ void k_radix2k_emit_gt_batch(const float* __restrict__ scores_all,
                                        int seq_end, int pos0, int k,
                                        Radix2KState* st_arr, int32_t* __restrict__ sel_all) {
    const int t = blockIdx.y;
    const int seq_len = pos0 + t + 1;
    Radix2KState* st = &st_arr[t];
    const float* scores = scores_all + (size_t) t * seq_end;
    int32_t* sel_idx = sel_all + (size_t) t * k;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) > thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

__global__ void k_radix2k_emit_eq_batch(const float* __restrict__ scores_all,
                                        int seq_end, int pos0, int k,
                                        Radix2KState* st_arr, int32_t* __restrict__ sel_all) {
    const int t = blockIdx.y;
    const int seq_len = pos0 + t + 1;
    Radix2KState* st = &st_arr[t];
        const float* scores = scores_all + (size_t) t * seq_end;
    int32_t* sel_idx = sel_all + (size_t) t * k;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) == thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}


// ==================== Phase 9: >3,000 tok/s Ultra-Optimization Kernels ====================

// 1. Parallel Conv1D + SiLU across BOTH channels and T (no serial T loop!)
// Grid: ((conv_channels + 255) / 256, T), Block: 256
__global__ void k_ssm_conv1d_silu_batch_par_f32(const float* __restrict__ conv_state, // [3, C]
                                                const float* __restrict__ qkv_in,     // [T, C]
                                                const float* __restrict__ w_conv,     // [C, 4]
                                                float* __restrict__ conv_out,         // [T, C]
                                                int C,
                                                int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= C || t >= T) return;
    const float s0 = (t >= 3) ? qkv_in[(size_t) (t - 3) * C + c] : conv_state[(size_t) t * C + c];
    const float s1 = (t >= 2) ? qkv_in[(size_t) (t - 2) * C + c] : conv_state[(size_t) (t + 1) * C + c];
    const float s2 = (t >= 1) ? qkv_in[(size_t) (t - 1) * C + c] : conv_state[(size_t) (t + 2) * C + c];
    const float s3 = qkv_in[(size_t) t * C + c];
    const float* wc = w_conv + c * 4;
    const float acc = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + s3 * wc[3];
    conv_out[(size_t) t * C + c] = acc / (1.0f + __expf(-acc));
}

// Update conv_state [3, C] after T tokens
__global__ void k_ssm_conv1d_update_state_f32(float* __restrict__ conv_state,
                                              const float* __restrict__ qkv_in,
                                              int C,
                                              int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    if (T >= 3) {
        conv_state[0 * C + c] = qkv_in[(size_t) (T - 3) * C + c];
        conv_state[1 * C + c] = qkv_in[(size_t) (T - 2) * C + c];
        conv_state[2 * C + c] = qkv_in[(size_t) (T - 1) * C + c];
    } else if (T == 2) {
        conv_state[0 * C + c] = conv_state[2 * C + c];
        conv_state[1 * C + c] = qkv_in[0 * C + c];
        conv_state[2 * C + c] = qkv_in[1 * C + c];
    } else if (T == 1) {
        conv_state[0 * C + c] = conv_state[1 * C + c];
        conv_state[1 * C + c] = conv_state[2 * C + c];
        conv_state[2 * C + c] = qkv_in[0 * C + c];
    }
}

// 2. Pre-exp GDN alpha/beta: stores exp(gate) directly so recurrence does ZERO expf!
__global__ void k_gdn_exp_gate_beta_batch_f32(const float* __restrict__ alpha_in, // [T, 32]
                                              const float* __restrict__ beta_in,  // [T, 32]
                                              const float* __restrict__ dt_bias,  // [32]
                                              const float* __restrict__ ssm_a,    // [32]
                                              float* __restrict__ exp_gate_out,   // [T, 32]
                                              float* __restrict__ beta_out,       // [T, 32]
                                              int n_v_heads) {
    const int t = blockIdx.x;
    const int h = threadIdx.x;
    if (h >= n_v_heads) return;
    const size_t idx = (size_t) t * n_v_heads + h;
    float b = beta_in[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
    float a = alpha_in[idx] + dt_bias[h];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    exp_gate_out[idx] = expf(ssm_a[h] * sp);
}

// 3. Zero-sync 2-Column-per-Warp Register-Resident Multi-Token GDN!
// Loads q/k ONCE per 2 columns, ZERO __syncthreads(), ZERO expf inside loop!
// Grid: (h_v=32, 1, 16), Block: (32, 4) = 128 threads -> 8 cols per block
__global__ void __launch_bounds__(128, 4)
k_gdn_step_multi_2col_f32(float* __restrict__ state,          // [128, h_v, 128]
                          const float* __restrict__ conv_out, // [T, conv_channels]
                          const float* __restrict__ exp_gate, // [T, h_v] (already expf!)
                          const float* __restrict__ beta,     // [T, h_v]
                          float* __restrict__ output,         // [T, h_v * 128]
                          int conv_channels,
                          int h_k,
                          int h_v,
                          int T,
                          float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;                     // 0..31
    const int col0 = blockIdx.z * 8 + threadIdx.y * 2; // 0, 2, 4, ..., 126
    const int col1 = col0 + 1;
    const int qk_head = head / (h_v / h_k);
    const int key_dim = h_k * 128;

    float s0[4], s1[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t base = ((size_t) (r * 32 + lane) * h_v + head) * 128;
        s0[r] = state[base + col0];
        s1[r] = state[base + col1];
    }

    for (int t = 0; t < T; ++t) {
        const float* row = conv_out + (size_t) t * conv_channels;
        const float* q = row + qk_head * 128;
        const float* k = row + key_dim + qk_head * 128;
        const float* v = row + 2 * key_dim + head * 128;

        const float g_val = exp_gate[(size_t) t * h_v + head];
        const float b_val = beta[(size_t) t * h_v + head];

        float k_reg[4], q_reg[4];
        float kv0 = 0.0f, kv1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            k_reg[r] = __ldg(&k[i]);
            q_reg[r] = __ldg(&q[i]);
            kv0 += s0[r] * k_reg[r];
            kv1 += s1[r] * k_reg[r];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kv0 += __shfl_xor_sync(0xffffffffu, kv0, off);
            kv1 += __shfl_xor_sync(0xffffffffu, kv1, off);
        }

        const float d0 = (__ldg(&v[col0]) - g_val * kv0) * b_val;
        const float d1 = (__ldg(&v[col1]) - g_val * kv1) * b_val;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s0[r] = g_val * s0[r] + k_reg[r] * d0;
            s1[r] = g_val * s1[r] + k_reg[r] * d1;
            a0 += s0[r] * q_reg[r];
            a1 += s1[r] * q_reg[r];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, off);
            a1 += __shfl_xor_sync(0xffffffffu, a1, off);
        }

        if (lane == 0) {
            float* out_h = output + ((size_t) t * h_v + head) * 128;
            out_h[col0] = a0 * scale;
            out_h[col1] = a1 * scale;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t base = ((size_t) (r * 32 + lane) * h_v + head) * 128;
        state[base + col0] = s0[r];
        state[base + col1] = s1[r];
    }
}

// 4. FP16-input Causal Indexer ReLU Weighted Sum (cuts 206 GB -> 103 GB HBM traffic!)
__global__ void k_indexer_relu_wsum_causal_batch_f16(const __half* __restrict__ dots, // [seq_end, sub_T, 64]
                                                     const float* __restrict__ iw,    // [sub_T, 64]
                                                     float* __restrict__ scores,      // [sub_T, seq_end]
                                                     int seq_end,
                                                     int sub_T,
                                                     int pos0,
                                                     int n_idx_head) {
    const int k_pos = blockIdx.x * blockDim.y + threadIdx.y;
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 32
    if (k_pos >= seq_end || t >= sub_T) return;

    if (k_pos > pos0 + t) {
        if (lane == 0) scores[(size_t) t * seq_end + k_pos] = -1e30f;
        return;
    }
    const __half2* drow2 = reinterpret_cast<const __half2*>(dots + ((size_t) k_pos * sub_T + t) * n_idx_head);
    const float2* wt2 = reinterpret_cast<const float2*>(iw + (size_t) t * n_idx_head);
    const float2 d = __half22float2(drow2[lane]);
    const float2 w = wt2[lane];
    float sum = (d.x > 0.0f ? w.x * d.x : 0.0f) + (d.y > 0.0f ? w.y * d.y : 0.0f);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) scores[(size_t) t * seq_end + k_pos] = sum;
}

// 5. Register-cached 1-pass FP16->FP16 MLA Softmax (cuts scores HBM traffic in HALF!)
__global__ void k_mla_softmax_f16_to_f16_fast(const __half* __restrict__ scores,
                                              __half* __restrict__ probs_f16,
                                              int stride_k,
                                              int pos0,
                                              int causal,
                                              float kq_scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int valid_k = causal ? (pos0 + t + 1) : stride_k;
    const __half* s_row = scores + ((size_t) t * gridDim.x + h) * stride_k;
    __half* p_row = probs_f16 + ((size_t) t * gridDim.x + h) * stride_k;

    float r[8];
    float local_max = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k = tid + j * 256;
        if (k < valid_k) {
            float v = __half2float(s_row[k]) * kq_scale;
            r[j] = v;
            local_max = fmaxf(local_max, v);
        } else {
            r[j] = -1e30f;
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : -1e30f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) smem[0] = v;
    }
    __syncthreads();
    const float m_max = smem[0];

    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k = tid + j * 256;
        if (k < valid_k) {
            float e = __expf(r[j] - m_max);
            r[j] = e;
            local_sum += e;
        } else {
            r[j] = 0.0f;
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    const float inv_l = smem[0];

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k = tid + j * 256;
        if (k < stride_k) {
            p_row[k] = __float2half_rn(r[j] * inv_l);
        }
    }
}

// 6. FP16->FP16 SwiGLU-clamp + FP16->FP32 Weighted Scatter-Add for 8-Expert Batched MoE
__global__ void k_swiglu_clamp_f16_to_f16(const __half* __restrict__ gate,
                                          const __half* __restrict__ up,
                                          __half* __restrict__ out_f16,
                                          int total,
                                          float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = fminf(__half2float(gate[i]), limit);
    float u = fmaxf(-limit, fminf(limit, __half2float(up[i])));
    out_f16[i] = __float2half_rn((g / (1.0f + __expf(-g))) * u);
}

__global__ void k_scatter_add_weighted_f16_to_f32(const __half* __restrict__ src,   // [M, dim]
                                                  const int32_t* __restrict__ idx,  // [M]
                                                  const float* __restrict__ weights,// [M]
                                                  float* __restrict__ dst,          // [T, dim]
                                                  int M,
                                                  int dim) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= dim) return;
    atomicAdd(&dst[(size_t) idx[m] * dim + i], __half2float(src[(size_t) m * dim + i]) * weights[m]);
}


// ==================== Phase 10: 1-Launch Batch GPU Embedding ====================
// Grid: (n_blocks = n_embd/256, T), Block: 256 (1 thread per element!)
__global__ void k_embed_batch_q4k_f32(const uint8_t* __restrict__ emb_w,
                                      const int32_t* __restrict__ toks,
                                      float* __restrict__ out,
                                      int n_embd) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x; // 0..255
    const int n_blocks = n_embd / 256;
    const int tok = toks[t];
    const uint8_t* blk = emb_w + ((size_t) tok * n_blocks + b) * 144;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;

    const int grp = i >> 6;          // 0..3 (each 64 elems)
    const int in_grp = i & 63;       // 0..63
    const int is = grp * 2 + (in_grp >= 32 ? 1 : 0); // 0..7
    uint8_t s_u8, m_u8;
    if (is < 4) {
        s_u8 = sc[is] & 63;
        m_u8 = sc[is + 4] & 63;
    } else {
        s_u8 = (sc[is + 4] & 0x0F) | ((sc[is - 4] >> 6) << 4);
        m_u8 = (sc[is + 4] >> 4)   | ((sc[is] >> 6) << 4);
    }
    const uint8_t qbyte = qs[grp * 32 + (in_grp & 31)];
    const int q = (in_grp < 32) ? (qbyte & 0x0F) : (qbyte >> 4);
    out[(size_t) t * n_embd + b * 256 + i] = d * (float) s_u8 * (float) q - dmin * (float) m_u8;
}

__global__ void k_embed_batch_q6k_f32(const uint8_t* __restrict__ emb_w,
                                      const int32_t* __restrict__ toks,
                                      float* __restrict__ out,
                                      int n_embd) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x; // 0..255
    const int n_blocks = n_embd / 256;
    const int tok = toks[t];
    const uint8_t* blk = emb_w + ((size_t) tok * n_blocks + b) * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = __half2float(*reinterpret_cast<const __half*>(blk + 208));

    const int half128 = i >> 7;      // 0 or 1
    const int l = i & 127;           // 0..127
    const int quad = l >> 5;         // 0..3
    const int rem = l & 31;          // 0..31
    const int ql_idx = half128 * 64 + (quad & 1) * 32 + rem;
    const int qh_idx = half128 * 32 + rem;
    const int low4 = (quad < 2) ? (ql[ql_idx] & 0x0F) : (ql[ql_idx] >> 4);
    const int high2 = (qh[qh_idx] >> (quad * 2)) & 0x03;
    const int q = (low4 | (high2 << 4)) - 32;
    const int is = i >> 4;           // 0..15
    out[(size_t) t * n_embd + b * 256 + i] = d * (float) sc[is] * (float) q;
}

__global__ void k_embed_batch_f32(const float* __restrict__ emb_w,
                                  const int32_t* __restrict__ toks,
                                  float* __restrict__ out,
                                  int n_embd) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    out[(size_t) t * n_embd + i] = emb_w[(size_t) toks[t] * n_embd + i];
}


// ==================== Phase 11: Fused Flash-Indexer WMMA Tensor-Core Kernel ====================
// Fuses Q[64,128] @ K[64,128]^T + ReLU + 64-head weighted sum + causal mask in shared memory!
// Reuses K-tile across BT=4 tokens (4x less idx_k_cache traffic) and eliminates pf_idx_dots HBM writes (268x less write)!
// Grid: ((seq_end + 63) / 64, (sub_T + 3) / 4), Block: 128 (4 warps)
__device__ __forceinline__ void hmma_m8n8k4_rc(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}

__global__ void __launch_bounds__(128, 2)
k_flash_indexer_wmma_f16(const __half* __restrict__ idx_q_f16, // [sub_T, 64, 128]
                         const __half* __restrict__ idx_k_f16, // [seq_end, 128]
                         const float* __restrict__ idx_w,      // [sub_T, 64]
                         float* __restrict__ scores,           // [sub_T, seq_end]
                         int seq_end,
                         int sub_T,
                         int pos0) {
    using namespace nvcuda;
    // Phase 22: 2x4 Register-Tiled WMMA (32x64 per warp, 4 warps = 64x128), 45.3 KB smem -> 2 blocks/SM!
    // Reuses b_frag across 2 a_frags (6 LDS per 8 mma_sync = +67% Tensor Core feed!)
    extern __shared__ char fi_smem[];
    __half* sh_k    = reinterpret_cast<__half*>(fi_smem);          // 128 * 136 * 2 = 34,816 B
    __half* sh_q    = sh_k + 128 * 136;                            //  64 *  72 * 2 =  9,216 B (2 halves of 64)
    float*  sh_w    = reinterpret_cast<float*>(sh_q + 64 * 72);    //  64 * 4       =    256 B
    float*  sh_wsum = sh_w + 64;                                   //   2 * 128 * 4 =  1,024 B
    // Total dynamic smem = 45,312 B (< 48 KB -> 2 active blocks/SM on V100!)

    const int k0 = blockIdx.x * 128;
    const int t_base = blockIdx.y * 16;
    const int bt_cnt = min(16, sub_T - t_base);
    const int tid = threadIdx.x;   // 0..127 (4 warps)
    const int warp_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31

    if (k0 > pos0 + t_base + bt_cnt - 1) {
        if (k0 + tid < seq_end) {
            for (int bt = 0; bt < bt_cnt; ++bt) {
                scores[(size_t) (t_base + bt) * seq_end + (k0 + tid)] = -1e30f;
            }
        }
        return;
    }

    // Load 128 keys x 128 halfs = 2048 int4s ONCE and reuse across all 16 tokens!
    for (int idx = tid; idx < 2048; idx += 128) {
        const int row = idx >> 4;          // 0..127
        const int col = (idx & 15) * 8;    // 0, 8, ..., 120
        int4 v = make_int4(0, 0, 0, 0);
        if (k0 + row < seq_end) {
            v = *reinterpret_cast<const int4*>(idx_k_f16 + (size_t) (k0 + row) * 128 + col);
        }
        *reinterpret_cast<int4*>(sh_k + row * 136 + col) = v;
    }
    __syncthreads();

    // 4 warps: w_row = warp_id & 1 (0 -> heads 0..31, 1 -> heads 32..63), w_k = warp_id >> 1 (0 -> keys 0..63, 1 -> keys 64..127)
    const int w_row = warp_id & 1;
    const int w_k   = warp_id >> 1;
    const int k_tile_off = w_k * 64;
    const int lane_r0 = (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r0_a = w_row * 32 + lane_r0;
    const int r0_b = w_row * 32 + 16 + lane_r0;
    const int c_base = ((lane & 8) ? 8 : 0) + ((lane & 2) ? 2 : 0);
    const bool is_col_leader = ((lane & 21) == 0);
    const int qa_row = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 3);
    const int kb_row = ((lane & 16) >> 2) + (lane & 8) + (lane & 3);
    const __half* sq_r0 = sh_q + (w_row * 32 + qa_row) * 72;
    const __half* sq_r1 = sh_q + (w_row * 32 + 16 + qa_row) * 72;

    for (int bt = 0; bt < bt_cnt; ++bt) {
        const int t = t_base + bt;
        if (k0 > pos0 + t) {
            if (k0 + tid < seq_end) scores[(size_t) t * seq_end + (k0 + tid)] = -1e30f;
            continue;
        }

        if (tid < 64) sh_w[tid] = idx_w[(size_t) t * 64 + tid];

        float c0[4][8], c1[4][8];
        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { c0[nk][i] = 0.0f; c1[nk][i] = 0.0f; }
        }

        const __half* q_ptr = idx_q_f16 + (size_t) t * 64 * 128;
        // Phase 52b: Register-prefetch kh=1 during kh=0 HMMA + drop redundant trailing __syncthreads()!
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int row = idx >> 3;
            const int col = (idx & 7) * 8;
            *reinterpret_cast<int4*>(sh_q + row * 72 + col) =
                __ldg(reinterpret_cast<const int4*>(q_ptr + (size_t) row * 128 + col));
        }
        __syncthreads();

        int4 q_kh1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int row = idx >> 3;
            const int col = (idx & 7) * 8;
            q_kh1[i] = __ldg(reinterpret_cast<const int4*>(q_ptr + (size_t) row * 128 + 64 + col));
        }
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(sq_r0 + kk);
            const uint4 a1 = *reinterpret_cast<const uint4*>(sq_r1 + kk);
            #pragma unroll
            for (int nk = 0; nk < 4; ++nk) {
                const uint4 b = *reinterpret_cast<const uint4*>(sh_k + (k_tile_off + nk * 16 + kb_row) * 136 + kk);
                hmma_m8n8k4_rc(c0[nk], a0.x, a0.y, b.x, b.y);
                hmma_m8n8k4_rc(c1[nk], a1.x, a1.y, b.x, b.y);
                hmma_m8n8k4_rc(c0[nk], a0.z, a0.w, b.z, b.w);
                hmma_m8n8k4_rc(c1[nk], a1.z, a1.w, b.z, b.w);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int row = idx >> 3;
            const int col = (idx & 7) * 8;
            *reinterpret_cast<int4*>(sh_q + row * 72 + col) = q_kh1[i];
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(sq_r0 + kk);
            const uint4 a1 = *reinterpret_cast<const uint4*>(sq_r1 + kk);
            #pragma unroll
            for (int nk = 0; nk < 4; ++nk) {
                const uint4 b = *reinterpret_cast<const uint4*>(sh_k + (k_tile_off + nk * 16 + kb_row) * 136 + 64 + kk);
                hmma_m8n8k4_rc(c0[nk], a0.x, a0.y, b.x, b.y);
                hmma_m8n8k4_rc(c1[nk], a1.x, a1.y, b.x, b.y);
                hmma_m8n8k4_rc(c0[nk], a0.z, a0.w, b.z, b.w);
                hmma_m8n8k4_rc(c1[nk], a1.z, a1.w, b.z, b.w);
            }
        }

        const float wa0 = sh_w[r0_a], wa1 = sh_w[r0_a + 2];
        const float wb0 = sh_w[r0_b], wb1 = sh_w[r0_b + 2];
        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            float s0 = fmaxf(c0[nk][0], 0.0f) * wa0 + fmaxf(c0[nk][2], 0.0f) * wa1
                     + fmaxf(c1[nk][0], 0.0f) * wb0 + fmaxf(c1[nk][2], 0.0f) * wb1;
            float s1 = fmaxf(c0[nk][1], 0.0f) * wa0 + fmaxf(c0[nk][3], 0.0f) * wa1
                     + fmaxf(c1[nk][1], 0.0f) * wb0 + fmaxf(c1[nk][3], 0.0f) * wb1;
            float s4 = fmaxf(c0[nk][4], 0.0f) * wa0 + fmaxf(c0[nk][6], 0.0f) * wa1
                     + fmaxf(c1[nk][4], 0.0f) * wb0 + fmaxf(c1[nk][6], 0.0f) * wb1;
            float s5 = fmaxf(c0[nk][5], 0.0f) * wa0 + fmaxf(c0[nk][7], 0.0f) * wa1
                     + fmaxf(c1[nk][5], 0.0f) * wb0 + fmaxf(c1[nk][7], 0.0f) * wb1;
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 1);  s5 += __shfl_xor_sync(0xffffffffu, s5, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);  s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 4);  s5 += __shfl_xor_sync(0xffffffffu, s5, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 16); s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 16); s5 += __shfl_xor_sync(0xffffffffu, s5, 16);
            if (is_col_leader) {
                float* dst = sh_wsum + w_row * 128 + k_tile_off + nk * 16 + c_base;
                dst[0] = s0; dst[1] = s1; dst[4] = s4; dst[5] = s5;
            }
        }
        __syncthreads();
        if (k0 + tid < seq_end) {
            const int k_pos = k0 + tid;
            scores[(size_t) t * seq_end + k_pos] = (k_pos > pos0 + t)
                ? -1e30f
                : (sh_wsum[tid] + sh_wsum[128 + tid]);
        }
        __syncthreads();
    }
}

// ==================== Phase 12: CUDA Graph Device-Pointer Decode Kernels ====================

__global__ void k_rope_yarn_dpos_f32(float* __restrict__ x,
                                     int n_heads, int head_dim, int n_rot,
                                     const int32_t* __restrict__ d_pos, int neox,
                                     float freq_base, float freq_scale,
                                     float ext_factor, float attn_factor,
                                     float corr0, float corr1) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const int half = n_rot / 2;
    if (h >= n_heads || i >= half) return;
    const int pos = *d_pos;

    float* xh = x + (size_t) h * head_dim;
    const float theta_extrap = (float) pos * powf(freq_base, -2.0f * (float) i / (float) n_rot);
    const float theta_interp = freq_scale * theta_extrap;
    float ramp = 0.0f;
    if (ext_factor > 0.0f) {
        float denom = fmaxf(0.001f, corr1 - corr0);
        float y = ((float) i - corr0) / denom;
        ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
    }
    const float theta = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
    float s, c;
    __sincosf(theta, &s, &c);
    c *= attn_factor;
    s *= attn_factor;

    if (neox) {
        const float x0 = xh[i];
        const float x1 = xh[i + half];
        xh[i]        = x0 * c - x1 * s;
        xh[i + half] = x0 * s + x1 * c;
    } else {
        const float x0 = xh[2 * i];
        const float x1 = xh[2 * i + 1];
        xh[2 * i]     = x0 * c - x1 * s;
        xh[2 * i + 1] = x0 * s + x1 * c;
    }
}

__global__ void k_store_kv_dpos_f16(const float* __restrict__ kv_cmpr,
                                    const float* __restrict__ k_pe,
                                    __half* __restrict__ kv_cache,
                                    const int32_t* __restrict__ d_pos,
                                    int n_lora_kv, int n_rot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int dk = n_lora_kv + n_rot;
    if (i >= dk) return;
    const int pos = *d_pos;
    float v = (i < n_lora_kv) ? kv_cmpr[i] : k_pe[i - n_lora_kv];
    kv_cache[(size_t) pos * dk + i] = __float2half_rn(v);
}


// Phase 56b: 6-in-1 Fused MLA Indexer Prep (idx_k rmsnorm+rope+store_f16 + idx_q rope+f16 + idx_w scale)
// Grid: (use_sparse ? n_idx_heads + 1 : 1), Block: 128 -> eliminates 40 launches/tok on st_idx!
__global__ void k_mla_idx_prep_dpos_f16(const float* __restrict__ idx_k,
                                        const float* __restrict__ idx_k_norm,
                                        __half* __restrict__ idx_cache,
                                        const float* __restrict__ idx_q,
                                        __half* __restrict__ idx_q_f16,
                                        float* __restrict__ idx_w,
                                        int n_idx_heads, int idx_dim, int n_rot,
                                        const int32_t* __restrict__ d_pos,
                                        float freq_base, float freq_scale,
                                        float ext_factor, float attn_factor,
                                        float corr0, float corr1,
                                        float iw_scale, int do_q) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int pos = *d_pos;
    const int half = n_rot >> 1;

    auto yarn_cs = [&](int i, float& s, float& c) {
        const float theta_extrap = (float) pos * powf(freq_base, -2.0f * (float) i / (float) n_rot);
        const float theta_interp = freq_scale * theta_extrap;
        float ramp = 0.0f;
        if (ext_factor > 0.0f) {
            const float y = ((float) i - corr0) / fmaxf(0.001f, corr1 - corr0);
            ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        }
        const float theta = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
        __sincosf(theta, &s, &c);
        c *= attn_factor;
        s *= attn_factor;
    };

    if (b == 0) {
        // Block 0: idx_k RMSNorm(128) + YaRN RoPE(neox=1) + store_f16 (+ idx_w scale if do_q)
        __shared__ float sk[128];
        __shared__ float sred[4];
        const float v = (tid < idx_dim) ? idx_k[tid] : 0.0f;
        float ss = v * v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) sred[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float t = (tid < 4) ? sred[tid] : 0.0f;
            t += __shfl_down_sync(0xffffffffu, t, 2);
            t += __shfl_down_sync(0xffffffffu, t, 1);
            if (tid == 0) sred[0] = rsqrtf(t / (float) idx_dim + 1e-6f);
        }
        __syncthreads();
        if (tid < idx_dim) sk[tid] = v * sred[0] * __ldg(idx_k_norm + tid);
        __syncthreads();

        __half* dst = idx_cache + (size_t) pos * idx_dim;
        if (tid < half) {
            float s, c;
            yarn_cs(tid, s, c);
            const float x0 = sk[tid];
            const float x1 = sk[tid + half];
            dst[tid]        = __float2half_rn(x0 * c - x1 * s);
            dst[tid + half] = __float2half_rn(x0 * s + x1 * c);
        } else if (tid >= n_rot && tid < idx_dim) {
            dst[tid] = __float2half_rn(sk[tid]);
        }
        if (do_q && tid < n_idx_heads) {
            idx_w[tid] *= iw_scale;
        }
        return;
    }

    // Blocks 1..n_idx_heads: idx_q[h] YaRN RoPE(neox=1) + F32->F16
    const int h = b - 1;
    if (!do_q || h >= n_idx_heads) return;
    const float* src = idx_q + (size_t) h * idx_dim;
    __half* dst = idx_q_f16 + (size_t) h * idx_dim;
    if (tid < half) {
        float s, c;
        yarn_cs(tid, s, c);
        const float x0 = src[tid];
        const float x1 = src[tid + half];
        dst[tid]        = __float2half_rn(x0 * c - x1 * s);
        dst[tid + half] = __float2half_rn(x0 * s + x1 * c);
    } else if (tid >= n_rot && tid < idx_dim) {
        dst[tid] = __float2half_rn(src[tid]);
    }
}

// Phase 56b: 3-in-1 Fused MLA Split Q + YaRN RoPE(q_pe) + YaRN RoPE(k_pe) -> eliminates 16 launches/tok!
// Grid: (n_head + 1), Block: 128
__global__ void k_mla_split_q_rope_qk_dpos_f32(const float* __restrict__ q_all,
                                               float* __restrict__ q_nope,
                                               float* __restrict__ q_pe,
                                               float* __restrict__ k_pe,
                                               int n_head, int d_nope, int d_rot,
                                               const int32_t* __restrict__ d_pos,
                                               float freq_base, float freq_scale,
                                               float ext_factor, float attn_factor,
                                               float corr0, float corr1) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int pos = *d_pos;
    const int half = d_rot >> 1;

    auto yarn_cs = [&](int i, float& s, float& c) {
        const float theta_extrap = (float) pos * powf(freq_base, -2.0f * (float) i / (float) d_rot);
        const float theta_interp = freq_scale * theta_extrap;
        float ramp = 0.0f;
        if (ext_factor > 0.0f) {
            const float y = ((float) i - corr0) / fmaxf(0.001f, corr1 - corr0);
            ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        }
        const float theta = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
        __sincosf(theta, &s, &c);
        c *= attn_factor;
        s *= attn_factor;
    };

    if (b < n_head) {
        const float* src = q_all + (size_t) b * (d_nope + d_rot);
        for (int i = tid; i < d_nope; i += 128) {
            q_nope[(size_t) b * d_nope + i] = src[i];
        }
        if (tid < half) {
            float s, c;
            yarn_cs(tid, s, c);
            const float x0 = src[d_nope + 2 * tid];
            const float x1 = src[d_nope + 2 * tid + 1];
            float* dst = q_pe + (size_t) b * d_rot;
            dst[2 * tid]     = x0 * c - x1 * s;
            dst[2 * tid + 1] = x0 * s + x1 * c;
        }
    } else if (b == n_head && tid < half) {
        float s, c;
        yarn_cs(tid, s, c);
        const float x0 = k_pe[2 * tid];
        const float x1 = k_pe[2 * tid + 1];
        k_pe[2 * tid]     = x0 * c - x1 * s;
        k_pe[2 * tid + 1] = x0 * s + x1 * c;
    }
}

__global__ void k_store_idx_k_dpos_f16(const float* __restrict__ idx_k,
                                       __half* __restrict__ idx_cache,
                                       const int32_t* __restrict__ d_pos,
                                       int dim) {
    const int i = threadIdx.x;
    if (i >= dim) return;
    idx_cache[(size_t) (*d_pos) * dim + i] = __float2half_rn(idx_k[i]);
}

// Single-token Fused Flash-Indexer WMMA reading *d_pos (CUDA Graph capturable!)
// Grid: ((seq_cap + 63) / 64), Block: 128 (4 warps)
__global__ void __launch_bounds__(128, 2)
k_flash_indexer_wmma_dpos_f16(const __half* __restrict__ idx_q_f16, // [64, 128]
                              const __half* __restrict__ idx_k_f16, // [max_ctx, 128]
                              const float* __restrict__ idx_w,      // [64]
                              float* __restrict__ scores,           // [max_ctx]
                              const int32_t* __restrict__ d_pos) {
    using namespace nvcuda;
    const int seq_len = (*d_pos) + 1;
    const int k0 = blockIdx.x * 64;
    if (k0 >= seq_len) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    __shared__ __half sh_k[64][136];
    __shared__ union {
        __half sh_q[64][136];
        float  sh_c[64][68];
    } u;
    __shared__ float sh_w[64];
    __shared__ float sh_red[64];

    for (int idx = tid; idx < 1024; idx += 128) {
        const int row = idx >> 4;
        const int col = (idx & 15) * 8;
        int4 kv = make_int4(0, 0, 0, 0);
        if (k0 + row < seq_len) {
            kv = *reinterpret_cast<const int4*>(idx_k_f16 + (size_t) (k0 + row) * 128 + col);
        }
        *reinterpret_cast<int4*>(&sh_k[row][col]) = kv;
        *reinterpret_cast<int4*>(&u.sh_q[row][col]) =
            *reinterpret_cast<const int4*>(idx_q_f16 + (size_t) row * 128 + col);
    }
    if (tid < 64) sh_w[tid] = idx_w[tid];
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[4];
    #pragma unroll
    for (int nk = 0; nk < 4; ++nk) wmma::fill_fragment(c_frag[nk], 0.0f);

    #pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::load_matrix_sync(a_frag, &u.sh_q[warp_id * 16][kk], 136);
        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, &sh_k[nk * 16][kk], 136);
            wmma::mma_sync(c_frag[nk], a_frag, b_frag, c_frag[nk]);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int nk = 0; nk < 4; ++nk) {
        wmma::store_matrix_sync(&u.sh_c[warp_id * 16][nk * 16], c_frag[nk], 68, wmma::mem_row_major);
    }
    __syncthreads();

    const int k_local = tid & 63;
    const int half_id = tid >> 6;
    const int h0 = half_id * 32;
    float sum = 0.0f;
    #pragma unroll
    for (int h = 0; h < 32; ++h) {
        float v = u.sh_c[h0 + h][k_local];
        if (v > 0.0f) sum += sh_w[h0 + h] * v;
    }
    if (half_id == 1) sh_red[k_local] = sum;
    __syncthreads();
    if (half_id == 0 && k0 + k_local < seq_len) {
        scores[k0 + k_local] = sum + sh_red[k_local];
    }
}

__global__ void k_radix_hist_dpos(const float* __restrict__ scores, const int32_t* __restrict__ d_pos, int shift, RadixTopKState* st) {
    const int seq_len = (*d_pos) + 1;
    __shared__ uint32_t sh[256];
    const int tid = threadIdx.x;
    if (tid < 256) sh[tid] = 0;
    __syncthreads();
    const uint32_t prefix = st->prefix;
    const uint32_t mask = st->mask;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < seq_len; i += stride) {
        uint32_t o = f32_to_ord(scores[i]);
        if ((o & mask) == prefix) {
            uint32_t bin = (o >> shift) & 0xFFu;
            atomicAdd(&sh[bin], 1u);
        }
    }
    __syncthreads();
    if (tid < 256 && sh[tid] > 0) atomicAdd(&st->hist[tid], sh[tid]);
}

__global__ void k_radix_emit_gt_dpos(const float* __restrict__ scores, const int32_t* __restrict__ d_pos,
                                     int k, RadixTopKState* st, int32_t* __restrict__ sel_idx) {
    const int seq_len = (*d_pos) + 1;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) > thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

__global__ void k_radix_emit_eq_dpos(const float* __restrict__ scores, const int32_t* __restrict__ d_pos,
                                     int k, RadixTopKState* st, int32_t* __restrict__ sel_idx) {
    const int seq_len = (*d_pos) + 1;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) == thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

__global__ void k_mla_sparse_attn_splitk_dpos_f16(const float* __restrict__ Qcur,
                                                  const __half* __restrict__ k_cache,
                                                  const int32_t* __restrict__ sel_idx,
                                                  float* __restrict__ part_out,
                                                  float* __restrict__ part_m,
                                                  float* __restrict__ part_l,
                                                  const int32_t* __restrict__ d_pos,
                                                  int top_k,
                                                  int split_k,
                                                  float kq_scale) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_sel = (sel_idx != nullptr) ? top_k : ((*d_pos) + 1);
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    __shared__ float q_sh[576];
    const float* qt = Qcur + (size_t) h * 576;
    for (int i = tid; i < 576; i += 256) q_sh[i] = qt[i];
    __syncthreads();

    const float q0 = q_sh[2 * tid];
    const float q1 = q_sh[2 * tid + 1];
    const float qr0 = (tid < 32) ? q_sh[512 + 2 * tid] : 0.0f;
    const float qr1 = (tid < 32) ? q_sh[512 + 2 * tid + 1] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;
    __shared__ float dot_smem[8];

    for (int s = s0; s < s1; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);
        const float2 kv = __half22float2(kr2[tid]);
        float partial = q0 * kv.x + q1 * kv.y;
        if (tid < 32) {
            const float2 kr = __half22float2(kr2[256 + tid]);
            partial += qr0 * kr.x + qr1 * kr.y;
        }
        for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
        if (lane == 0) dot_smem[warp] = partial;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? dot_smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[0] = v * kq_scale;
        }
        __syncthreads();
        const float logit = dot_smem[0];

        const float next_max = fmaxf(m_max, logit);
        const float alpha = __expf(m_max - next_max);
        const float p = __expf(logit - next_max);
        l_sum = l_sum * alpha + p;
        m_max = next_max;
        acc0 = acc0 * alpha + p * kv.x;
        acc1 = acc1 * alpha + p * kv.y;
    }

    float* po = part_out + ((size_t) h * split_k + sp) * 512;
    po[2 * tid] = acc0;
    po[2 * tid + 1] = acc1;
    if (tid == 0) {
        part_m[h * split_k + sp] = m_max;
        part_l[h * split_k + sp] = l_sum;
    }
}


// ==================== Phase 13: 1-Weight-Read Multi-Vector __dp4a GEMV (MTP Speculative Verify) ====================

// Reads each Q4_K weight block ONCE from HBM and computes dot products for all B tokens in registers!
// Grid: ((n_out + 3) / 4), Block: 128 (4 warps, 1 row per warp)
// Phase 32c (1Cat PR #268): 128-bit uint4 coalesced Q4_K weight loads (8 threads/row, 4 rows/warp, 16 rows/CTA)!
// Grid: ((n_out + 15) / 16), Block: 128
template <int B>
__global__ void k_gemv_q4k_q81_vec_f32(const uint8_t* __restrict__ W,
                                       const Q81BlockDev* __restrict__ x_q8, // [B, n_in/32]
                                       float* __restrict__ Y,                // [B, n_out]
                                       int n_in,
                                       int n_out) {
    const int row_in_cta = threadIdx.x >> 3; // 0..15
    const int t8         = threadIdx.x & 7;  // 0..7 (8 threads/row -> 128B cache line via uint4)
    const int row        = blockIdx.x * 16 + row_in_cta;
    const int n_blocks   = n_in / 256;
    const int x_stride   = n_in / 32;

    __shared__ uint32_t s_xq_u32[B * 128 * 9]; // 36.8 KB: holds up to B=8, n_in=4096, reused across 16 rows!
    const Q81BlockDev* x_src = x_q8;
    if (B <= 8 && n_in <= 4096) {
        const int tot_u32 = B * x_stride * 9;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8);
        for (int i = threadIdx.x; i < tot_u32; i += 128) s_xq_u32[i] = src[i];
        __syncthreads();
        x_src = reinterpret_cast<const Q81BlockDev*>(s_xq_u32);
    }
    if (row >= n_out) return;

    const uint8_t* row_ptr = W + (size_t) row * n_blocks * 144;
    const int j64    = t8 >> 1; // 0..3
    const int h16    = t8 & 1;  // 0..1
    const int sub_lo = j64 * 2;
    const int sub_hi = sub_lo + 1;

    float acc[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 144;
        const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
        int sc_lo, mn_lo, sc_hi, mn_hi;
        get_scale_min_k4_dev(sub_lo, blk + 4, sc_lo, mn_lo);
        get_scale_min_k4_dev(sub_hi, blk + 4, sc_hi, mn_hi);
        const float d_sc_lo = dm.x * (float) sc_lo, dmin_lo = dm.y * (float) mn_lo;
        const float d_sc_hi = dm.x * (float) sc_hi, dmin_hi = dm.y * (float) mn_hi;

        // Single 128-bit LDG.E.128 covers both sub_lo (low nibble) and sub_hi (high nibble)!
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(blk + 16 + t8 * 16));
        {
            const int32_t v0 = (int32_t) (q.x & 0x0F0F0F0Fu);
            const int32_t v1 = (int32_t) (q.y & 0x0F0F0F0Fu);
            const int32_t v2 = (int32_t) (q.z & 0x0F0F0F0Fu);
            const int32_t v3 = (int32_t) (q.w & 0x0F0F0F0Fu);
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                const Q81BlockDev* xb = x_src + m * x_stride + b * 8 + sub_lo;
                const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
                int sumi = __dp4a(v0, xq32[0], 0);
                sumi = __dp4a(v1, xq32[1], sumi);
                sumi = __dp4a(v2, xq32[2], sumi);
                sumi = __dp4a(v3, xq32[3], sumi);
                const float2 dsf = __half22float2(xb->ds);
                acc[m] += d_sc_lo * dsf.x * (float) sumi;
                if (h16 == 0) acc[m] -= dmin_lo * dsf.y;
            }
        }
        {
            const int32_t v0 = (int32_t) ((q.x >> 4) & 0x0F0F0F0Fu);
            const int32_t v1 = (int32_t) ((q.y >> 4) & 0x0F0F0F0Fu);
            const int32_t v2 = (int32_t) ((q.z >> 4) & 0x0F0F0F0Fu);
            const int32_t v3 = (int32_t) ((q.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                const Q81BlockDev* xb = x_src + m * x_stride + b * 8 + sub_hi;
                const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
                int sumi = __dp4a(v0, xq32[0], 0);
                sumi = __dp4a(v1, xq32[1], sumi);
                sumi = __dp4a(v2, xq32[2], sumi);
                sumi = __dp4a(v3, xq32[3], sumi);
                const float2 dsf = __half22float2(xb->ds);
                acc[m] += d_sc_hi * dsf.x * (float) sumi;
                if (h16 == 0) acc[m] -= dmin_hi * dsf.y;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        acc[m] += __shfl_down_sync(0xffffffffu, acc[m], 4);
        acc[m] += __shfl_down_sync(0xffffffffu, acc[m], 2);
        acc[m] += __shfl_down_sync(0xffffffffu, acc[m], 1);
        if (t8 == 0) Y[(size_t) m * n_out + row] = acc[m];
    }
}

template <int B>
__global__ void k_gemv_q6k_q81_vec_f32(const uint8_t* __restrict__ W,
                                       const Q81BlockDev* __restrict__ x_q8, // [B, n_in/32]
                                       float* __restrict__ Y,                // [B, n_out]
                                       int n_in,
                                       int n_out) {
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    const int n_blocks = n_in / 256;
    const int x_stride = n_in / 32;

    __shared__ uint32_t s_xq_u32[B * 128 * 9]; // 36.8 KB
    const Q81BlockDev* x_src = x_q8;
    if (B <= 8 && n_in <= 4096) {
        const int tot_u32 = B * x_stride * 9;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8);
        for (int i = threadIdx.x; i < tot_u32; i += 256) s_xq_u32[i] = src[i];
        __syncthreads();
        x_src = reinterpret_cast<const Q81BlockDev*>(s_xq_u32);
    }
    if (row >= n_out) return;

    const uint8_t* row_ptr = W + (size_t) row * n_blocks * 210;
    const int sub      = lane >> 2;
    const int t        = lane & 3;
    const int n        = sub >> 2;
    const int qu       = sub & 3;
    const int ql_shift = (qu >= 2) ? 4 : 0;
    const int qh_shift = qu * 2;
    const int sc_idx   = 2 * qu + (t >> 1);

    float acc[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 210;
        const float d = h2f_u8(blk + 208);
        const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192)[8 * n + sc_idx];
        const float d_sc = d * (float) sc;

        const uint8_t* qlp = blk + 64 * n + ((qu & 1) ? 32 : 0) + 8 * t;
        const uint8_t* qhp = blk + 128 + 32 * n + 8 * t;
        const uint2 qlr = ldg_u2_align2(qlp);
        const uint2 qhr = ldg_u2_align2(qhp);

        const int32_t v0 = (int32_t) (((qlr.x >> ql_shift) & 0x0F0F0F0Fu) | (((qhr.x >> qh_shift) & 0x03030303u) << 4));
        const int32_t v1 = (int32_t) (((qlr.y >> ql_shift) & 0x0F0F0F0Fu) | (((qhr.y >> qh_shift) & 0x03030303u) << 4));

        #pragma unroll
        for (int m = 0; m < B; ++m) {
            const Q81BlockDev* xb = x_src + m * x_stride + b * 8 + sub;
            const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 8 * t);
            const int32_t x0 = xq32[0], x1 = xq32[1];
            int sumi = __dp4a(v0, x0, 0);
            sumi = __dp4a(v1, x1, sumi);
            int sum32 = __dp4a(0x20202020, x0, 0);
            sum32 = __dp4a(0x20202020, x1, sum32);
            const float d_x = __low2float(xb->ds);
            acc[m] += d_sc * d_x * (float) (sumi - sum32);
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
        if (lane == 0) Y[(size_t) m * n_out + row] = acc[m];
    }
}

template <int B>
__global__ void k_gemv_f32_vec_f32(const float* __restrict__ W,
                                   const float* __restrict__ X, // [B, n_in]
                                   float* __restrict__ Y,       // [B, n_out]
                                   int n_in,
                                   int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const float* wrow = W + (size_t) row * n_in;

    float acc[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) acc[m] = 0.0f;

    for (int k = lane; k < n_in; k += 32) {
        const float wv = wrow[k];
        #pragma unroll
        for (int m = 0; m < B; ++m) acc[m] += wv * X[(size_t) m * n_in + k];
    }
    #pragma unroll
    for (int m = 0; m < B; ++m) {
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
        if (lane == 0) Y[(size_t) m * n_out + row] = acc[m];
    }
}

// Batched 2-pass Argmax over B rows of [B, vocab_size] -> out_toks[B]
// Pass 1: Grid (256, B), Block 256
__global__ void k_argmax_batch_pass1_f32(const float* __restrict__ logits,
                                         int vocab_size,
                                         float* __restrict__ part_vals,   // [B, 256]
                                         int32_t* __restrict__ part_ids) {// [B, 256]
    const int b = blockIdx.y;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t) b * vocab_size;
    float best_v = -1e30f;
    int32_t best_i = 0;
    const int stride = gridDim.x * blockDim.x;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sv[tid] : -1e30f;
        int32_t idx = (tid < 8) ? si[tid] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (tid == 0) {
            part_vals[(size_t) b * gridDim.x + bid] = v;
            part_ids[(size_t) b * gridDim.x + bid] = idx;
        }
    }
}

// Pass 2: Grid B, Block 256
__global__ void k_argmax_batch_pass2_f32(const float* __restrict__ part_vals,
                                         const int32_t* __restrict__ part_ids,
                                         int n_parts,
                                         int32_t* __restrict__ out_toks) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float best_v = (tid < n_parts) ? part_vals[(size_t) b * n_parts + tid] : -1e30f;
    int32_t best_i = (tid < n_parts) ? part_ids[(size_t) b * n_parts + tid] : 0;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sv[tid] : -1e30f;
        int32_t idx = (tid < 8) ? si[tid] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (tid == 0) out_toks[b] = idx;
    }
}


// ==================== Phase 13b: CUDA-Graph-Ready Speculative Verify Kernels ====================

// Zero-cuBLAS Batched Gated RMSNorm (B <= 4):
// 1) k_rmsnorm_batch_f32<<<B, 256>>> (already exists!)
// 2) k_gn_up_silu_batch_f32<<<dim3(r, B), 256>>> -> mid[B, r]
__global__ void k_gn_up_silu_batch_f32(const float* __restrict__ norm_in, // [B, dim]
                                       const float* __restrict__ w_up,    // [r, dim]
                                       float* __restrict__ mid_out,       // [B, r]
                                       int dim) {
    const int j = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* x = norm_in + (size_t) b * dim;
    const float* w = w_up + (size_t) j * dim;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) sum += x[i] * w[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) mid_out[(size_t) b * gridDim.x + j] = v / (1.0f + __expf(-v));
    }
}

// 3) k_gn_down_apply_batch_f32<<<dim3((dim+255)/256, B), 256>>>
__global__ void k_gn_down_apply_batch_f32(const float* __restrict__ norm_in, // [B, dim]
                                          const float* __restrict__ mid_in,  // [B, r]
                                          const float* __restrict__ w_down,  // [dim, r]
                                          float* __restrict__ out,           // [B, dim]
                                          float* __restrict__ residual_add,  // [B, dim] or nullptr
                                          int dim, int r, float post_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= dim) return;
    const float* m = mid_in + (size_t) b * r;
    const float* wd = w_down + (size_t) i * r;
    float g = 0.0f;
    #pragma unroll 8
    for (int j = 0; j < r; ++j) g += wd[j] * m[j];
    const size_t idx = (size_t) b * dim + i;
    float val = (2.0f * post_scale) * norm_in[idx] / (1.0f + __expf(-g));
    if (residual_add) {
        float res = residual_add[idx] + val;
        residual_add[idx] = res;
        if (out && out != residual_add) out[idx] = res;
    } else {
        out[idx] = val;
    }
}

// Device-pos batch RoPE: Grid (n_heads, B), Block 32
__global__ void k_rope_yarn_batch_dpos_f32(float* __restrict__ x,
                                           int n_heads, int head_dim, int n_rot,
                                           const int32_t* __restrict__ d_pos0, int neox,
                                           float freq_base, float freq_scale,
                                           float ext_factor, float attn_factor,
                                           float corr0, float corr1) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const int half = n_rot / 2;
    if (h >= n_heads || i >= half) return;
    const int pos = (*d_pos0) + t;
    float* xh = x + ((size_t) t * n_heads + h) * head_dim;

    const float theta_extrap = (float) pos * powf(freq_base, -2.0f * (float) i / (float) n_rot);
    const float theta_interp = freq_scale * theta_extrap;
    float ramp = 0.0f;
    if (ext_factor > 0.0f) {
        float denom = fmaxf(0.001f, corr1 - corr0);
        float y = ((float) i - corr0) / denom;
        ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
    }
    const float theta = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
    float s, c;
    __sincosf(theta, &s, &c);
    c *= attn_factor;
    s *= attn_factor;

    if (neox) {
        const float x0 = xh[i];
        const float x1 = xh[i + half];
        xh[i]        = x0 * c - x1 * s;
        xh[i + half] = x0 * s + x1 * c;
    } else {
        const float x0 = xh[2 * i];
        const float x1 = xh[2 * i + 1];
        xh[2 * i]     = x0 * c - x1 * s;
        xh[2 * i + 1] = x0 * s + x1 * c;
    }
}

__global__ void k_store_kv_batch_dpos_f16(const float* __restrict__ kv_cmpr,
                                          const float* __restrict__ k_pe,
                                          __half* __restrict__ kv_cache,
                                          const int32_t* __restrict__ d_pos0,
                                          int n_lora_kv, int n_rot) {
    const int t = blockIdx.x;
    const int dk = n_lora_kv + n_rot;
    const int pos = (*d_pos0) + t;
    __half* dst = kv_cache + (size_t) pos * dk;
    const float* c_src = kv_cmpr + (size_t) t * n_lora_kv;
    const float* p_src = k_pe + (size_t) t * n_rot;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) {
        dst[i] = __float2half_rn((i < n_lora_kv) ? c_src[i] : p_src[i - n_lora_kv]);
    }
}

__global__ void k_store_idx_k_batch_dpos_f16(const float* __restrict__ idx_k,
                                             __half* __restrict__ idx_cache,
                                             const int32_t* __restrict__ d_pos0,
                                             int dim) {
    const int t = blockIdx.x;
    const int i = threadIdx.x;
    if (i >= dim) return;
    idx_cache[(size_t) ((*d_pos0) + t) * dim + i] = __float2half_rn(idx_k[(size_t) t * dim + i]);
}

// Batched Flash-Indexer WMMA reading *d_pos0 (B <= 4, CUDA Graph capturable!)
// Grid: ((seq_cap + 63) / 64, 1), Block: 128
__global__ void __launch_bounds__(128, 2)
k_flash_indexer_wmma_batch_dpos_f16(const __half* __restrict__ idx_q_f16, // [B, 64, 128]
                                    const __half* __restrict__ idx_k_f16, // [max_ctx, 128]
                                    const float* __restrict__ idx_w,      // [B, 64]
                                    float* __restrict__ scores,           // [B, score_stride]
                                    const int32_t* __restrict__ d_pos0,
                                    int B,
                                    int score_stride) {
    using namespace nvcuda;
    const int pos0 = *d_pos0;
    const int seq_end = pos0 + B;
    const int k0 = blockIdx.x * 64;
    if (k0 >= seq_end) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    __shared__ __half sh_k[64][136];
    __shared__ union {
        __half sh_q[64][136];
        float  sh_c[64][68];
    } u;
    __shared__ float sh_w[64];
    __shared__ float sh_red[64];

    for (int idx = tid; idx < 1024; idx += 128) {
        const int row = idx >> 4;
        const int col = (idx & 15) * 8;
        int4 v = make_int4(0, 0, 0, 0);
        if (k0 + row < seq_end) {
            v = *reinterpret_cast<const int4*>(idx_k_f16 + (size_t) (k0 + row) * 128 + col);
        }
        *reinterpret_cast<int4*>(&sh_k[row][col]) = v;
    }
    __syncthreads();

    for (int t = 0; t < B; ++t) {
        if (k0 > pos0 + t) {
            if (tid < 64 && k0 + tid < seq_end) {
                scores[(size_t) t * score_stride + (k0 + tid)] = -1e30f;
            }
            continue;
        }
        const __half* q_ptr = idx_q_f16 + (size_t) t * 64 * 128;
        for (int idx = tid; idx < 1024; idx += 128) {
            const int row = idx >> 4;
            const int col = (idx & 15) * 8;
            *reinterpret_cast<int4*>(&u.sh_q[row][col]) =
                *reinterpret_cast<const int4*>(q_ptr + (size_t) row * 128 + col);
        }
        if (tid < 64) sh_w[tid] = idx_w[(size_t) t * 64 + tid];
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[4];
        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) wmma::fill_fragment(c_frag[nk], 0.0f);

        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::load_matrix_sync(a_frag, &u.sh_q[warp_id * 16][kk], 136);
            #pragma unroll
            for (int nk = 0; nk < 4; ++nk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, &sh_k[nk * 16][kk], 136);
                wmma::mma_sync(c_frag[nk], a_frag, b_frag, c_frag[nk]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            wmma::store_matrix_sync(&u.sh_c[warp_id * 16][nk * 16], c_frag[nk], 68, wmma::mem_row_major);
        }
        __syncthreads();

        const int k_local = tid & 63;
        const int half_id = tid >> 6;
        const int h0 = half_id * 32;
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < 32; ++h) {
            float v = u.sh_c[h0 + h][k_local];
            if (v > 0.0f) sum += sh_w[h0 + h] * v;
        }
        if (half_id == 1) sh_red[k_local] = sum;
        __syncthreads();
        if (half_id == 0 && k0 + k_local < seq_end) {
            const int k_pos = k0 + k_local;
            scores[(size_t) t * score_stride + k_pos] = (k_pos > pos0 + t) ? -1e30f : (sum + sh_red[k_local]);
        }
        __syncthreads();
    }
}

// Device-pos batch Radix2K hist / emit_gt / emit_eq
__global__ void k_radix2k_hist_batch_dpos(const float* __restrict__ scores_all,
                                          int score_stride,
                                          const int32_t* __restrict__ d_pos0,
                                          int shift, uint32_t bin_mask,
                                          Radix2KState* st_arr) {
    const int t = blockIdx.y;
    const int seq_len = (*d_pos0) + t + 1;
    Radix2KState* st = &st_arr[t];
    const float* scores = scores_all + (size_t) t * score_stride;
    __shared__ uint32_t sh[2048];
    const int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    const uint32_t prefix = st->prefix;
    const uint32_t mask = st->mask;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < seq_len; i += stride) {
        uint32_t o = f32_to_ord(scores[i]);
        if ((o & mask) == prefix) atomicAdd(&sh[(o >> shift) & bin_mask], 1u);
    }
    __syncthreads();
    for (int i = tid; i < 2048; i += blockDim.x) {
        uint32_t c = sh[i];
        if (c > 0) atomicAdd(&st->hist[i], c);
    }
}

__global__ void k_radix2k_emit_gt_batch_dpos(const float* __restrict__ scores_all,
                                             int score_stride, const int32_t* __restrict__ d_pos0,
                                             int k, Radix2KState* st_arr, int32_t* __restrict__ sel_all) {
    const int t = blockIdx.y;
    const int seq_len = (*d_pos0) + t + 1;
    Radix2KState* st = &st_arr[t];
    const float* scores = scores_all + (size_t) t * score_stride;
    int32_t* sel_idx = sel_all + (size_t) t * k;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) > thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

__global__ void k_radix2k_emit_eq_batch_dpos(const float* __restrict__ scores_all,
                                             int score_stride, const int32_t* __restrict__ d_pos0,
                                             int k, Radix2KState* st_arr, int32_t* __restrict__ sel_all) {
    const int t = blockIdx.y;
    const int seq_len = (*d_pos0) + t + 1;
    Radix2KState* st = &st_arr[t];
        const float* scores = scores_all + (size_t) t * score_stride;
    int32_t* sel_idx = sel_all + (size_t) t * k;
    const uint32_t thresh = st->prefix;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < seq_len; i += stride) {
        if (f32_to_ord(scores[i]) == thresh) {
            uint32_t pos = atomicAdd(&st->out_count, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
}

// Batched Split-K Sparse MLA Attention for B <= 4 in ONE launch!
// Grid: (n_head=32, split_k, B), Block: 256
__global__ void k_mla_sparse_attn_splitk_batch_dpos_f16(const float* __restrict__ Qcur,      // [B, 32, 576]
                                                        const __half* __restrict__ k_cache,  // [max_ctx, 576]
                                                        const int32_t* __restrict__ sel_all, // [B, top_k] or nullptr
                                                        float* __restrict__ part_out,        // [B, 32, split_k, 512]
                                                        float* __restrict__ part_m,          // [B, 32, split_k]
                                                        float* __restrict__ part_l,          // [B, 32, split_k]
                                                        const int32_t* __restrict__ d_pos0,
                                                        int top_k, int split_k, float kq_scale) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_sel = (sel_all != nullptr) ? top_k : ((*d_pos0) + t + 1);
    const int32_t* sel_idx = (sel_all != nullptr) ? (sel_all + (size_t) t * top_k) : nullptr;
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    __shared__ float q_sh[576];
    const float* qt = Qcur + ((size_t) t * 32 + h) * 576;
    for (int i = tid; i < 576; i += 256) q_sh[i] = qt[i];
    __syncthreads();

    const float q0 = q_sh[2 * tid];
    const float q1 = q_sh[2 * tid + 1];
    const float qr0 = (tid < 32) ? q_sh[512 + 2 * tid] : 0.0f;
    const float qr1 = (tid < 32) ? q_sh[512 + 2 * tid + 1] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;
    __shared__ float dot_smem[8];

    for (int s = s0; s < s1; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);
        const float2 kv = __half22float2(kr2[tid]);
        float partial = q0 * kv.x + q1 * kv.y;
        if (tid < 32) {
            const float2 kr = __half22float2(kr2[256 + tid]);
            partial += qr0 * kr.x + qr1 * kr.y;
        }
        for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
        if (lane == 0) dot_smem[warp] = partial;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? dot_smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[0] = v * kq_scale;
        }
        __syncthreads();
        const float logit = dot_smem[0];

        const float next_max = fmaxf(m_max, logit);
        const float alpha = __expf(m_max - next_max);
        const float p = __expf(logit - next_max);
        l_sum = l_sum * alpha + p;
        m_max = next_max;
        acc0 = acc0 * alpha + p * kv.x;
        acc1 = acc1 * alpha + p * kv.y;
    }

    const size_t base = ((size_t) t * 32 + h) * split_k + sp;
    float* po = part_out + base * 512;
    po[2 * tid] = acc0;
    po[2 * tid + 1] = acc1;
    if (tid == 0) {
        part_m[base] = m_max;
        part_l[base] = l_sum;
    }
}

__global__ void k_mla_sparse_attn_merge_batch_f32(const float* __restrict__ part_out,
                                                  const float* __restrict__ part_m,
                                                  const float* __restrict__ part_l,
                                                  float* __restrict__ out,
                                                  int split_k) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t hbase = ((size_t) t * 32 + h) * split_k;
    float m_max = -1e30f;
    for (int sp = 0; sp < split_k; ++sp) m_max = fmaxf(m_max, part_m[hbase + sp]);
    float acc0 = 0.0f, acc1 = 0.0f, l_sum = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        float w = __expf(part_m[hbase + sp] - m_max);
        l_sum += part_l[hbase + sp] * w;
        const float* po = part_out + (hbase + sp) * 512;
        acc0 += po[2 * tid] * w;
        acc1 += po[2 * tid + 1] * w;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* oh = out + ((size_t) t * 32 + h) * 512;
    oh[2 * tid] = acc0 * inv_l;
    oh[2 * tid + 1] = acc1 * inv_l;
}


// ==================== Phase 14: High-BW Lossless Decode Ultra-Kernels ====================

// 1a. Fused RMSNorm + Gate-Up + SiLU (replaces 2 launches with 1, 100% float4 coalesced!)
// Grid: 16 (rank=16), Block: 256
__global__ void k_rmsnorm_gate_up_f32(const float* __restrict__ x,
                                      const float* __restrict__ weight,
                                      const float* __restrict__ gate_up, // [16, dim]
                                      float* __restrict__ norm_out,      // [dim]
                                      float* __restrict__ mid_out,       // [16]
                                      int dim,
                                      float eps) {
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* gu4 = reinterpret_cast<const float4*>(gate_up + (size_t) j * dim);
    float4* no4 = reinterpret_cast<float4*>(norm_out);

    float4 xr[3];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        if (i < n4) {
            float4 v = __ldg(&x4[i]);
            xr[k] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        if (i < n4) {
            float4 xv = xr[k];
            float4 wv = __ldg(&w4[i]);
            float4 nx = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
            if (j == 0) no4[i] = nx;
            float4 gv = __ldg(&gu4[i]);
            dot += nx.x * gv.x + nx.y * gv.y + nx.z * gv.z + nx.w * gv.w;
        }
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if ((tid & 31) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) mid_out[j] = v / (1.0f + __expf(-v));
    }
}

// 1b. Coalesced float4 Gate-Down + Apply + Residual (80 blocks for dim=2560 = 100% V100 SM saturation!)
// Grid: (dim / 32), Block: 128 (4 threads per output elem i, each reads 1 float4 of gate_down[i*16])
// Phase 35c: Coalesced float4 Gate-Down + Apply + Residual + Optional Fused Q8_1 Quantization (eliminates quantize_q8_1 launch!)
__global__ void k_gated_norm_down_apply_vec4_f32(const float* __restrict__ norm_x,
                                                 const float* __restrict__ gate_down, // [dim, 16]
                                                 const float* __restrict__ mid,       // [16]
                                                 float* __restrict__ out,
                                                 float* __restrict__ residual_add,
                                                 int dim,
                                                 float post_scale,
                                                 Q81BlockDev* __restrict__ out_q8_1 = nullptr) {
    __shared__ float s_mid[16];
    __shared__ float s_val[32];
    const int tid = threadIdx.x;
    if (tid < 16) s_mid[tid] = mid[tid];
    __syncthreads();

    const int loc = tid >> 2;
    const int i = blockIdx.x * 32 + loc;
    const int sub4 = tid & 3;
    if (i < dim) {
        const float4 gd = reinterpret_cast<const float4*>(gate_down + (size_t) i * 16)[sub4];
        const int m0 = sub4 * 4;
        float g = gd.x * s_mid[m0] + gd.y * s_mid[m0 + 1] + gd.z * s_mid[m0 + 2] + gd.w * s_mid[m0 + 3];
        g += __shfl_down_sync(0xffffffffu, g, 2);
        g += __shfl_down_sync(0xffffffffu, g, 1);

        if (sub4 == 0) {
            float val = norm_x[i] * (2.0f / (1.0f + __expf(-g))) * post_scale;
            if (residual_add) {
                float res = residual_add[i] + val;
                residual_add[i] = res;
                if (out && out != residual_add) out[i] = res;
                if (out_q8_1) s_val[loc] = res;
            } else {
                out[i] = val;
                if (out_q8_1) s_val[loc] = val;
            }
        }
    }
    if (out_q8_1) {
        __syncthreads();
        if (tid < 32) {
            const float v = s_val[tid];
            float amax = fabsf(v);
            float sum = v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum  += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            Q81BlockDev& dst = out_q8_1[blockIdx.x];
            dst.qs[tid] = (int8_t) __float2int_rn(v * inv_d);
            if (tid == 0) dst.ds = __floats2half2_rn(d, sum);
        }
    }
}

// Phase 39a: Lossless Single-Launch Hardware-Cooperative 80-CTA Fused Gated RMSNorm (+ Residual + Q8_1)
// Replaces 2 launches with 1 cooperative launch, zero norm_out HBM traffic, all 80 SMs active!
__global__ void __launch_bounds__(128, 2)
k_gated_rmsnorm_fused_coop_f32(const float* __restrict__ x,
                               const float* __restrict__ weight,
                               const float* __restrict__ gate_up,      // [16, dim]
                               const float* __restrict__ gate_down,    // [dim, 16]
                               float* __restrict__ mid_acc,            // [80] scratch (16 x 5)
                               float* __restrict__ out,
                               float* __restrict__ residual_add,
                               int dim,
                               float eps,
                               float post_scale,
                               Q81BlockDev* __restrict__ out_q8_1) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int bid  = blockIdx.x;   // 0..79
    const int tid  = threadIdx.x;  // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4   = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(weight);

    __shared__ float sm[16];
    __shared__ float s_val[32];

    float ss = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        const float4 v = __ldg(&x4[i]);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) sm[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    const int j  = (int) (((uint32_t) bid * 52429u) >> 18); // exact bid / 5 for 0..79
    const int sk = bid - j * 5;
    const float4* gu4 = reinterpret_cast<const float4*>(gate_up + (size_t) j * dim);
    float dot = 0.0f;
    for (int i = sk * 128 + tid; i < n4; i += 640) {
        const float4 xv = __ldg(&x4[i]);
        const float4 wv = __ldg(&w4[i]);
        const float4 gv = __ldg(&gu4[i]);
        dot += (xv.x * wv.x * gv.x + xv.y * wv.y * gv.y +
                xv.z * wv.z * gv.z + xv.w * wv.w * gv.w);
    }
    dot *= inv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
    if (lane == 0) sm[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) mid_acc[j * 5 + sk] = v;
    }

    grid.sync();

    if (tid < 16) {
        const int base5 = tid * 5;
        const float v = mid_acc[base5 + 0] + mid_acc[base5 + 1] + mid_acc[base5 + 2] +
                        mid_acc[base5 + 3] + mid_acc[base5 + 4];
        sm[tid] = v / (1.0f + __expf(-v));
    }
    __syncthreads();

    const int loc  = tid >> 2;
    const int sub4 = tid & 3;
    const int m0   = sub4 * 4;
    const float ma = sm[m0], mb = sm[m0 + 1], mc = sm[m0 + 2], md = sm[m0 + 3];

    for (int base = bid * 32; base < dim; base += 80 * 32) {
        const int i = base + loc;
        if (i < dim) {
            const float4 g4 = __ldg(&reinterpret_cast<const float4*>(gate_down + (size_t) i * 16)[sub4]);
            float g = g4.x * ma + g4.y * mb + g4.z * mc + g4.w * md;
            g += __shfl_down_sync(0xffffffffu, g, 2);
            g += __shfl_down_sync(0xffffffffu, g, 1);
            if (sub4 == 0) {
                const float nx = __ldg(x + i) * inv * __ldg(weight + i);
                const float val = nx * (2.0f / (1.0f + __expf(-g))) * post_scale;
                if (residual_add) {
                    const float res = residual_add[i] + val;
                    residual_add[i] = res;
                    if (out && out != residual_add) out[i] = res;
                    if (out_q8_1) s_val[loc] = res;
                } else {
                    out[i] = val;
                    if (out_q8_1) s_val[loc] = val;
                }
            }
        }
        if (out_q8_1) {
            __syncthreads();
            if (tid < 32) {
                const float v = s_val[tid];
                float amax = fabsf(v);
                float sum = v;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    sum  += __shfl_xor_sync(0xffffffffu, sum, off);
                }
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                Q81BlockDev& dst = out_q8_1[base >> 5];
                dst.qs[tid] = (int8_t) __float2int_rn(v * inv_d);
                if (tid == 0) dst.ds = __floats2half2_rn(d, sum);
            }
            if (base + 80 * 32 < dim) __syncthreads();
        }
    }
}

// Phase 39c: Lossless 4-in-1 Back-to-Back Cooperative Pair Norm (post_norm + residual_add + next_norm + Q8_1)
// Collapses 4 launches -> 1 launch for all 64 pairs/tok (32 post_attn+ffn, 31 post_ffn+next_attn, 1 post_ffn+output)!
// Computes norm2 RMS on the fly during norm1's residual update (ZERO re-read of residual_x for RMS!).
// Requires dim == 2560 (80 CTAs x 32 elems = 2560 exact 1-pass), norm_gate_rank == 16.
__global__ void __launch_bounds__(128, 2)
k_gated_rmsnorm_pair_coop_f32(const float* __restrict__ in1,
                              const float* __restrict__ w1,
                              const float* __restrict__ gu1,           // [16, 2560]
                              const float* __restrict__ gd1,           // [2560, 16]
                              float*       __restrict__ res_x,         // [2560] updated in-place
                              const float* __restrict__ w2,
                              const float* __restrict__ gu2,           // [16, 2560]
                              const float* __restrict__ gd2,           // [2560, 16]
                              float*       __restrict__ mid_acc,       // [80] scratch
                              float*       __restrict__ out2,          // [2560]
                              Q81BlockDev* __restrict__ out2_q8_1,     // [80]
                              int dim,
                              float eps) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int bid  = blockIdx.x;   // 0..79
    const int tid  = threadIdx.x;  // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n4   = dim >> 2;     // 640
    const int j    = (int) (((uint32_t) bid * 52429u) >> 18);
    const int sk   = bid - j * 5;
    const int loc  = tid >> 2;     // 0..31
    const int sub4 = tid & 3;      // 0..3
    const int m0   = sub4 * 4;

    __shared__ float sm[16];
    __shared__ float s_val[32];

    // === STAGE 1: Norm 1 (in1 -> res_x += val1, accumulate res_x^2 per CTA) ===
    const float4* x1_4 = reinterpret_cast<const float4*>(in1);
    const float4* w1_4 = reinterpret_cast<const float4*>(w1);
    float ss1 = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        const float4 v = __ldg(&x1_4[i]);
        ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss1 += __shfl_down_sync(0xffffffffu, ss1, o);
    if (lane == 0) sm[warp] = ss1;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) sm[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv1 = sm[0];

    const float4* gu1_4 = reinterpret_cast<const float4*>(gu1 + (size_t) j * dim);
    float dot1 = 0.0f;
    for (int i = sk * 128 + tid; i < n4; i += 640) {
        const float4 xv = __ldg(&x1_4[i]);
        const float4 wv = __ldg(&w1_4[i]);
        const float4 gv = __ldg(&gu1_4[i]);
        dot1 += (xv.x * wv.x * gv.x + xv.y * wv.y * gv.y +
                 xv.z * wv.z * gv.z + xv.w * wv.w * gv.w);
    }
    dot1 *= inv1;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot1 += __shfl_down_sync(0xffffffffu, dot1, o);
    if (lane == 0) sm[warp] = dot1;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) mid_acc[j * 5 + sk] = v;
    }

    grid.sync();

    if (tid < 16) {
        const int b5 = tid * 5;
        const float v = mid_acc[b5 + 0] + mid_acc[b5 + 1] + mid_acc[b5 + 2] +
                        mid_acc[b5 + 3] + mid_acc[b5 + 4];
        sm[tid] = v / (1.0f + __expf(-v));
    }
    __syncthreads();

    {
        const int i = bid * 32 + loc;
        const float4 g4 = __ldg(&reinterpret_cast<const float4*>(gd1 + (size_t) i * 16)[sub4]);
        float g = g4.x * sm[m0] + g4.y * sm[m0 + 1] + g4.z * sm[m0 + 2] + g4.w * sm[m0 + 3];
        g += __shfl_down_sync(0xffffffffu, g, 2);
        g += __shfl_down_sync(0xffffffffu, g, 1);
        if (sub4 == 0) {
            const float nx1 = __ldg(in1 + i) * inv1 * __ldg(w1 + i);
            const float val1 = nx1 * (2.0f / (1.0f + __expf(-g)));
            const float res = res_x[i] + val1;
            res_x[i] = res;
            s_val[loc] = res;
        }
    }
    __syncthreads();
    if (tid < 32) {
        const float v = s_val[tid];
        float s2 = v * v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s2 += __shfl_down_sync(0xffffffffu, s2, o);
        if (tid == 0) mid_acc[bid] = s2; // CTA partial sum of res_x^2!
    }

    grid.sync();

    // === STAGE 2: Norm 2 (res_x -> out2 + out2_q8_1; inv2 from 80 partials, ZERO re-read of res_x!) ===
    {
        float s2 = (tid < 80) ? mid_acc[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s2 += __shfl_down_sync(0xffffffffu, s2, o);
        if (lane == 0) sm[warp] = s2;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? sm[lane] : 0.0f;
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) sm[0] = rsqrtf(v / (float) dim + eps);
        }
    }
    __syncthreads();
    const float inv2 = sm[0];

    const float4* rx4   = reinterpret_cast<const float4*>(res_x);
    const float4* w2_4  = reinterpret_cast<const float4*>(w2);
    const float4* gu2_4 = reinterpret_cast<const float4*>(gu2 + (size_t) j * dim);
    float dot2 = 0.0f;
    for (int i = sk * 128 + tid; i < n4; i += 640) {
        const float4 xv = rx4[i];
        const float4 wv = __ldg(&w2_4[i]);
        const float4 gv = __ldg(&gu2_4[i]);
        dot2 += (xv.x * wv.x * gv.x + xv.y * wv.y * gv.y +
                 xv.z * wv.z * gv.z + xv.w * wv.w * gv.w);
    }
    dot2 *= inv2;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot2 += __shfl_down_sync(0xffffffffu, dot2, o);
    if (lane == 0) sm[warp] = dot2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) mid_acc[j * 5 + sk] = v;
    }

    grid.sync();

    if (tid < 16) {
        const int b5 = tid * 5;
        const float v = mid_acc[b5 + 0] + mid_acc[b5 + 1] + mid_acc[b5 + 2] +
                        mid_acc[b5 + 3] + mid_acc[b5 + 4];
        sm[tid] = v / (1.0f + __expf(-v));
    }
    __syncthreads();

    {
        const int i = bid * 32 + loc;
        const float4 g4 = __ldg(&reinterpret_cast<const float4*>(gd2 + (size_t) i * 16)[sub4]);
        float g = g4.x * sm[m0] + g4.y * sm[m0 + 1] + g4.z * sm[m0 + 2] + g4.w * sm[m0 + 3];
        g += __shfl_down_sync(0xffffffffu, g, 2);
        g += __shfl_down_sync(0xffffffffu, g, 1);
        if (sub4 == 0) {
            const float nx2 = s_val[loc] * inv2 * __ldg(w2 + i); // s_val[loc] ALREADY HOLDS res_x[i] in SMEM!
            const float val2 = nx2 * (2.0f / (1.0f + __expf(-g)));
            out2[i] = val2;
            s_val[loc] = val2;
        }
    }
    if (out2_q8_1) {
        __syncthreads();
        if (tid < 32) {
            const float v = s_val[tid];
            float amax = fabsf(v);
            float sum = v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum  += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            Q81BlockDev& dst = out2_q8_1[bid];
            dst.qs[tid] = (int8_t) __float2int_rn(v * inv_d);
            if (tid == 0) dst.ds = __floats2half2_rn(d, sum);
        }
    }
}

// 2. 8-Head Shared-KV Split-K Sparse MLA Attention (8x less KV HBM reads!)
// Grid: (4 head-groups, split_k), Block: 256
__global__ void k_mla_sparse_attn_splitk_8h_f16(const float* __restrict__ Qcur,      // [32, 576]
                                                const __half* __restrict__ k_cache,  // [max_ctx, 576]
                                                const int32_t* __restrict__ sel_idx, // [top_k] or nullptr
                                                float* __restrict__ part_out,        // [32, split_k, 512]
                                                float* __restrict__ part_m,          // [32, split_k]
                                                float* __restrict__ part_l,          // [32, split_k]
                                                int n_sel_fixed,
                                                const int32_t* __restrict__ d_pos,   // optional: if non-null & sel_idx==null -> *d_pos+1
                                                int split_k,
                                                float kq_scale) {
    const int hg = blockIdx.x;    // 0..3
    const int sp = blockIdx.y;    // 0..split_k-1
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int n_sel = (sel_idx != nullptr) ? n_sel_fixed : (d_pos ? ((*d_pos) + 1) : n_sel_fixed);
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    // Load 8 Q heads [8, 576] into registers (q0[8], q1[8], qr0[8], qr1[8]) directly!
    float q0[8], q1[8], qr0[8], qr1[8];
    #pragma unroll
    for (int qh = 0; qh < 8; ++qh) {
        const float* qt = Qcur + (size_t) (hg * 8 + qh) * 576;
        q0[qh] = qt[2 * tid];
        q1[qh] = qt[2 * tid + 1];
        if (tid < 32) {
            qr0[qh] = qt[512 + 2 * tid];
            qr1[qh] = qt[512 + 2 * tid + 1];
        } else {
            qr0[qh] = 0.0f;
            qr1[qh] = 0.0f;
        }
    }

    float acc0[8], acc1[8], m_max[8], l_sum[8];
    #pragma unroll
    for (int qh = 0; qh < 8; ++qh) {
        acc0[qh] = 0.0f; acc1[qh] = 0.0f; m_max[qh] = -1e30f; l_sum[qh] = 0.0f;
    }
    __shared__ float dot_smem[8][8]; // [qh][warp]

    for (int s = s0; s < s1; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);
        // Load KV row ONCE for all 8 Q heads!
        const float2 kv = __half22float2(kr2[tid]);
        float2 kr = make_float2(0.0f, 0.0f);
        if (tid < 32) kr = __half22float2(kr2[256 + tid]);

        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            float partial = q0[qh] * kv.x + q1[qh] * kv.y + qr0[qh] * kr.x + qr1[qh] * kr.y;
            for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
            if (lane == 0) dot_smem[qh][warp] = partial;
        }
        __syncthreads();

        // Warp qh (0..7) reduces head qh in parallel!
        {
            float v = (lane < 8) ? dot_smem[warp][lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[warp][0] = v * kq_scale;
        }
        __syncthreads();

        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            const float logit = dot_smem[qh][0];
            const float next_max = fmaxf(m_max[qh], logit);
            const float alpha = __expf(m_max[qh] - next_max);
            const float p = __expf(logit - next_max);
            l_sum[qh] = l_sum[qh] * alpha + p;
            m_max[qh] = next_max;
            acc0[qh] = acc0[qh] * alpha + p * kv.x;
            acc1[qh] = acc1[qh] * alpha + p * kv.y;
        }
    }

    #pragma unroll
    for (int qh = 0; qh < 8; ++qh) {
        const int h = hg * 8 + qh;
        float* po = part_out + ((size_t) h * split_k + sp) * 512;
        po[2 * tid] = acc0[qh];
        po[2 * tid + 1] = acc1[qh];
        if (tid == 0) {
            part_m[h * split_k + sp] = m_max[qh];
            part_l[h * split_k + sp] = l_sum[qh];
        }
    }
}

// 3. Vectorized float4 MoE Router GEMV: Grid ((n_expert+3)/4), Block 128
__global__ void k_moe_router_gemv_vec4_f32(const float* __restrict__ W,
                                           const float* __restrict__ x,
                                           float* __restrict__ out,
                                           int n_in,
                                           int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const int n4 = n_in >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * n_in);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[row] = acc;
}

// 4. Shared-Memory x_q8 MoE Gate+Up+SwiGLU & Down+Combine (__dp4a)
__global__ void k_moe_q4k_gate_up_swiglu_dp4a_smem_f32(const uint8_t* __restrict__ gate_exps,
                                                       const uint8_t* __restrict__ up_exps,
                                                       const void* __restrict__ x_q8_1,
                                                       const int32_t* __restrict__ moe_ids,
                                                       float* __restrict__ moe_act,
                                                       int n_embd,
                                                       int n_ff_exp,
                                                       size_t exp_bytes,
                                                       float clamp_lim) {
    __shared__ uint32_t s_xq_u32[80 * 9]; // 80 Q8_1 blocks * 36 bytes = 2880 bytes
    const int n_u32 = (n_embd / 32) * 9;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(x_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += blockDim.x) s_xq_u32[i] = xq_u32[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int k    = blockIdx.y;
    if (row >= n_ff_exp) return;

    const int exp_id = moe_ids[k];
    const int n_blocks = n_embd / 256;
    const size_t row_off = (size_t) exp_id * exp_bytes + (size_t) row * n_blocks * 144;
    const Q81BlockDev* sxq = reinterpret_cast<const Q81BlockDev*>(s_xq_u32);
    const float g = dot_q4k_q81_warp(gate_exps + row_off, sxq, n_blocks, lane);
    const float u = dot_q4k_q81_warp(up_exps   + row_off, sxq, n_blocks, lane);
    if (lane == 0) {
        float gc = fminf(g, clamp_lim);
        float uc = fmaxf(-clamp_lim, fminf(clamp_lim, u));
        moe_act[(size_t) k * n_ff_exp + row] = (gc / (1.0f + __expf(-gc))) * uc;
    }
}

template <int TYPE>
__global__ void k_moe_down_combine_dp4a_smem_f32(const uint8_t* __restrict__ down_exps,
                                                 const void* __restrict__ act_q8_1,
                                                 const int32_t* __restrict__ moe_ids,
                                                 const float* __restrict__ moe_w,
                                                 const float* __restrict__ shared_out,
                                                 float* __restrict__ out,
                                                 int n_ff_exp,
                                                 int n_embd,
                                                 int top_k,
                                                 size_t exp_bytes) {
    __shared__ uint32_t s_aq_u32[8 * 24 * 9]; // 8 experts * 24 Q8_1 blocks * 36B = 6912 bytes
    __shared__ int32_t s_ids[8];
    __shared__ float s_w[8];
    const int n_u32 = top_k * (n_ff_exp / 32) * 9;
    const uint32_t* aq_u32 = reinterpret_cast<const uint32_t*>(act_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += blockDim.x) s_aq_u32[i] = aq_u32[i];
    if (threadIdx.x < top_k) {
        s_ids[threadIdx.x] = moe_ids[threadIdx.x];
        s_w[threadIdx.x] = moe_w[threadIdx.x];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_embd) return;

    const int n_blocks = n_ff_exp / 256;
    const int act_stride = n_ff_exp / 32;
    const size_t blk_bytes = (TYPE == 12) ? 144 : 210;
    const Q81BlockDev* saq = reinterpret_cast<const Q81BlockDev*>(s_aq_u32);

    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const uint8_t* row_ptr = down_exps + (size_t) s_ids[k] * exp_bytes + (size_t) row * n_blocks * blk_bytes;
        const float val = (TYPE == 12)
            ? dot_q4k_q81_warp(row_ptr, saq + k * act_stride, n_blocks, lane)
            : dot_q6k_q81_warp(row_ptr, saq + k * act_stride, n_blocks, lane);
        sum += s_w[k] * val;
    }
    if (lane == 0) out[row] = shared_out[row] + sum;
}


// ==================== Phase 15: High-Occupancy Zero-Spill Decode Kernels ====================

// 1. High-Occupancy MoE Router GEMV: 1 block (256 threads = 8 warps) per expert => 192 blocks = 19.2 warps/SM!
__global__ void k_moe_router_gemv_192b_f32(const float* __restrict__ W,
                                           const float* __restrict__ x,
                                           float* __restrict__ out,
                                           int n_in) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int n4 = n_in >> 2;    // 640
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * n_in);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) out[row] = v;
    }
}

// Phase 41a: Single-Launch Hardware-Cooperative MoE Router GEMV + Sigmoid + Top-8 (64 CTAs x 256 threads)
// Replaces k_moe_router_gemv_192b_f32 (5.0 us) + k_moe_sigmoid_topk_warp_f32 (9.2 us, local-mem spill!)
// with 1 launch (-31 launches/tok): 3 experts/CTA (3x fewer x reads) + zero-spill 6-warp SMEM Top-8!
__global__ void __launch_bounds__(256, 2)
k_moe_router_topk_coop_f32(const float* __restrict__ W,        // [192, n_in]
                           const float* __restrict__ x,        // [n_in]
                           const float* __restrict__ bias,     // [192] or nullptr
                           float* __restrict__ logits_scratch, // [192]
                           int32_t* __restrict__ out_ids,      // [top_k]
                           float* __restrict__ out_w,          // [top_k]
                           int n_in,
                           int n_expert,
                           int top_k,
                           float scale) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int bid  = blockIdx.x;   // 0..63
    const int tid  = threadIdx.x;  // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int n4   = n_in >> 2;
    const int e0   = bid * 3;

    const float4* x4  = reinterpret_cast<const float4*>(x);
    const float4* w0  = reinterpret_cast<const float4*>(W + (size_t) (e0 + 0) * n_in);
    const float4* w1  = reinterpret_cast<const float4*>(W + (size_t) (e0 + 1) * n_in);
    const float4* w2  = reinterpret_cast<const float4*>(W + (size_t) (e0 + 2) * n_in);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        const float4 xv = __ldg(&x4[i]);
        const float4 v0 = __ldg(&w0[i]);
        const float4 v1 = __ldg(&w1[i]);
        const float4 v2 = __ldg(&w2[i]);
        a0 += v0.x * xv.x + v0.y * xv.y + v0.z * xv.z + v0.w * xv.w;
        a1 += v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
        a2 += v2.x * xv.x + v2.y * xv.y + v2.z * xv.z + v2.w * xv.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
    }
    __shared__ float s_red[3][8];
    if (lane == 0) { s_red[0][warp] = a0; s_red[1][warp] = a1; s_red[2][warp] = a2; }
    __syncthreads();
    if (warp < 3) {
        float v = (lane < 8) ? s_red[warp][lane] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0 && (e0 + warp) < n_expert) {
            logits_scratch[e0 + warp] = v;
        }
    }

    grid.sync();

    // Block 0: Zero-barrier 1-warp SMEM Top-8 (0 syncthreads inside loop, 0 local-memory spills!)
    if (bid == 0) {
        __shared__ float s_sc[192];
        __shared__ float s_sig[192];
        if (tid < n_expert) {
            const float lg = logits_scratch[tid];
            const float sg = 1.0f / (1.0f + __expf(-lg));
            s_sig[tid] = sg;
            s_sc[tid]  = sg + (bias ? __ldg(bias + tid) : 0.0f);
        }
        __syncthreads();
        if (warp == 0) {
            int32_t sel_id[8];
            float   sel_w[8];
            float   w_sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float best_sc = -1e30f;
                int   best_id = 999999;
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    const int e = lane + j * 32;
                    const float sc = s_sc[e];
                    if (sc > best_sc) { best_sc = sc; best_id = e; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o_sc = __shfl_down_sync(0xffffffffu, best_sc, off);
                    const int   o_id = __shfl_down_sync(0xffffffffu, best_id, off);
                    if (o_sc > best_sc || (o_sc == best_sc && o_id < best_id)) {
                        best_sc = o_sc; best_id = o_id;
                    }
                }
                const int win = __shfl_sync(0xffffffffu, best_id, 0);
                if (lane == 0) {
                    const int w_id = (win >= 0 && win < n_expert) ? win : 0;
                    sel_id[k] = w_id;
                    const float sw = s_sig[w_id];
                    sel_w[k] = sw;
                    w_sum += sw;
                    s_sc[w_id] = -1e30f;
                }
                __syncwarp();
            }
            if (lane == 0) {
                const float inv = (w_sum > 1e-12f) ? (scale / w_sum) : 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    out_ids[k] = sel_id[k];
                    out_w[k]   = sel_w[k] * inv;
                }
            }
        }
    }
}

// 2. Zero-Register-Spill 8-Head Shared-KV Split-K Sparse MLA (stores Q in 9 KB __shared__ __half!)
// Grid: (4 head-groups, split_k), Block: 256
__global__ void __launch_bounds__(256, 2)
k_mla_sparse_attn_splitk_8h_smem_f16(const float* __restrict__ Qcur,      // [32, 576]
                                     const __half* __restrict__ k_cache,  // [max_ctx, 576]
                                     const int32_t* __restrict__ sel_idx, // [top_k] or nullptr
                                     float* __restrict__ part_out,        // [32, split_k, 512]
                                     float* __restrict__ part_m,          // [32, split_k]
                                     float* __restrict__ part_l,          // [32, split_k]
                                     int n_sel_fixed,
                                     const int32_t* __restrict__ d_pos,
                                     int split_k,
                                     float kq_scale) {
    const int hg = blockIdx.x;    // 0..3
    const int sp = blockIdx.y;    // 0..split_k-1
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int n_sel = (sel_idx != nullptr) ? n_sel_fixed : (d_pos ? ((*d_pos) + 1) : n_sel_fixed);
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    // 8 heads x 576 halfs = 9,216 bytes in shared memory (eliminates 32 regs/thread -> ZERO register spills!)
    __shared__ __half2 q_sh[8][288];
    for (int qh = 0; qh < 8; ++qh) {
        const float* qt = Qcur + (size_t) (hg * 8 + qh) * 576;
        q_sh[qh][tid] = __floats2half2_rn(qt[2 * tid], qt[2 * tid + 1]);
        if (tid < 32) {
            q_sh[qh][256 + tid] = __floats2half2_rn(qt[512 + 2 * tid], qt[512 + 2 * tid + 1]);
        }
    }
    __syncthreads();

    float acc0[8], acc1[8], m_max[8], l_sum[8];
    #pragma unroll
    for (int qh = 0; qh < 8; ++qh) {
        acc0[qh] = 0.0f; acc1[qh] = 0.0f; m_max[qh] = -1e30f; l_sum[qh] = 0.0f;
    }
    __shared__ float dot_smem[8][8];

    for (int s = s0; s < s1; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);
        const float2 kv = __half22float2(kr2[tid]);
        float2 kr = make_float2(0.0f, 0.0f);
        if (tid < 32) kr = __half22float2(kr2[256 + tid]);

        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            const float2 qv = __half22float2(q_sh[qh][tid]);
            float partial = qv.x * kv.x + qv.y * kv.y;
            if (tid < 32) {
                const float2 qr = __half22float2(q_sh[qh][256 + tid]);
                partial += qr.x * kr.x + qr.y * kr.y;
            }
            for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
            if (lane == 0) dot_smem[qh][warp] = partial;
        }
        __syncthreads();

        {
            float v = (lane < 8) ? dot_smem[warp][lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[warp][0] = v * kq_scale;
        }
        __syncthreads();

        #pragma unroll
        for (int qh = 0; qh < 8; ++qh) {
            const float logit = dot_smem[qh][0];
            const float next_max = fmaxf(m_max[qh], logit);
            const float alpha = __expf(m_max[qh] - next_max);
            const float p = __expf(logit - next_max);
            l_sum[qh] = l_sum[qh] * alpha + p;
            m_max[qh] = next_max;
            acc0[qh] = acc0[qh] * alpha + p * kv.x;
            acc1[qh] = acc1[qh] * alpha + p * kv.y;
        }
    }

    #pragma unroll
    for (int qh = 0; qh < 8; ++qh) {
        const int h = hg * 8 + qh;
        float* po = part_out + ((size_t) h * split_k + sp) * 512;
        po[2 * tid] = acc0[qh];
        po[2 * tid + 1] = acc1[qh];
        if (tid == 0) {
            part_m[h * split_k + sp] = m_max[qh];
            part_l[h * split_k + sp] = l_sum[qh];
        }
    }
}

// 3. 2-Way Split-Expert MoE Down+Combine (2 warps/row across 8 experts => 1280 blocks = 2x parallelism!)
// Grid: ((n_embd + 1) / 2), Block: 128 (4 warps = 2 rows x 2 expert-halves [0..3] & [4..7])
template <int TYPE>
__global__ void __launch_bounds__(128, 4)
k_moe_down_combine_dp4a_2w_f32(const uint8_t* __restrict__ down_exps,
                               const void* __restrict__ act_q8_1,
                               const int32_t* __restrict__ moe_ids,
                               const float* __restrict__ moe_w,
                               const float* __restrict__ shared_out,
                               float* __restrict__ out,
                               int n_ff_exp,
                               int n_embd,
                               int top_k,
                               size_t exp_bytes) {
    __shared__ uint32_t s_aq_u32[8 * 24 * 9];
    __shared__ int32_t s_ids[8];
    __shared__ float s_w[8];
    __shared__ float s_half[2];
    const int n_u32 = top_k * (n_ff_exp / 32) * 9;
    const uint32_t* aq_u32 = reinterpret_cast<const uint32_t*>(act_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += 128) s_aq_u32[i] = aq_u32[i];
    if (threadIdx.x < top_k) {
        s_ids[threadIdx.x] = moe_ids[threadIdx.x];
        s_w[threadIdx.x] = moe_w[threadIdx.x];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int r_loc = warp >> 1;       // 0 or 1
    const int h_id  = warp & 1;        // 0 => k=0..3, 1 => k=4..7
    const int row   = blockIdx.x * 2 + r_loc;
    if (row >= n_embd) return;

    const int n_blocks = n_ff_exp / 256;
    const int act_stride = n_ff_exp / 32;
    const size_t blk_bytes = (TYPE == 12) ? 144 : 210;
    const Q81BlockDev* saq = reinterpret_cast<const Q81BlockDev*>(s_aq_u32);

    const int k0 = h_id * 4;
    const int k1 = min(top_k, k0 + 4);
    float sum = 0.0f;
    for (int k = k0; k < k1; ++k) {
        const uint8_t* row_ptr = down_exps + (size_t) s_ids[k] * exp_bytes + (size_t) row * n_blocks * blk_bytes;
        const float val = (TYPE == 12)
            ? dot_q4k_q81_warp(row_ptr, saq + k * act_stride, n_blocks, lane)
            : dot_q6k_q81_warp(row_ptr, saq + k * act_stride, n_blocks, lane);
        sum += s_w[k] * val;
    }
    if (lane == 0 && h_id == 1) s_half[r_loc] = sum;
    __syncthreads();
    if (lane == 0 && h_id == 0) {
        out[row] = shared_out[row] + sum + s_half[r_loc];
    }
}


// ==================== Phase 15b: 4-Head Zero-Spill MLA + 1-Warp Zero-Sync Top-8 ====================

// 4-Head Register-Resident Split-K Sparse MLA: Grid (8, split_k=20) = 160 blocks, ZERO register spills!
__global__ void __launch_bounds__(256, 2)
k_mla_sparse_attn_splitk_4h_f16(const float* __restrict__ Qcur,
                                const __half* __restrict__ k_cache,
                                const int32_t* __restrict__ sel_idx,
                                float* __restrict__ part_out,
                                float* __restrict__ part_m,
                                float* __restrict__ part_l,
                                int n_sel_fixed,
                                const int32_t* __restrict__ d_pos,
                                int split_k,
                                float kq_scale) {
    const int hg = blockIdx.x;    // 0..7 (4 heads each)
    const int sp = blockIdx.y;    // 0..split_k-1
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int n_sel = (sel_idx != nullptr) ? n_sel_fixed : (d_pos ? ((*d_pos) + 1) : n_sel_fixed);
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    float q0[4], q1[4], qr0[4], qr1[4];
    #pragma unroll
    for (int qh = 0; qh < 4; ++qh) {
        const float* qt = Qcur + (size_t) (hg * 4 + qh) * 576;
        q0[qh] = qt[2 * tid];
        q1[qh] = qt[2 * tid + 1];
        if (tid < 32) {
            qr0[qh] = qt[512 + 2 * tid];
            qr1[qh] = qt[512 + 2 * tid + 1];
        } else {
            qr0[qh] = 0.0f;
            qr1[qh] = 0.0f;
        }
    }

    float acc0[4], acc1[4], m_max[4], l_sum[4];
    #pragma unroll
    for (int qh = 0; qh < 4; ++qh) {
        acc0[qh] = 0.0f; acc1[qh] = 0.0f; m_max[qh] = -1e30f; l_sum[qh] = 0.0f;
    }
    __shared__ float dot_smem[4][8];

    for (int s = s0; s < s1; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);
        const float2 kv = __half22float2(kr2[tid]);
        float2 kr = make_float2(0.0f, 0.0f);
        if (tid < 32) kr = __half22float2(kr2[256 + tid]);

        #pragma unroll
        for (int qh = 0; qh < 4; ++qh) {
            float partial = q0[qh] * kv.x + q1[qh] * kv.y + qr0[qh] * kr.x + qr1[qh] * kr.y;
            for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
            if (lane == 0) dot_smem[qh][warp] = partial;
        }
        __syncthreads();

        if (warp < 4) {
            float v = (lane < 8) ? dot_smem[warp][lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[warp][0] = v * kq_scale;
        }
        __syncthreads();

        #pragma unroll
        for (int qh = 0; qh < 4; ++qh) {
            const float logit = dot_smem[qh][0];
            const float next_max = fmaxf(m_max[qh], logit);
            const float alpha = __expf(m_max[qh] - next_max);
            const float p = __expf(logit - next_max);
            l_sum[qh] = l_sum[qh] * alpha + p;
            m_max[qh] = next_max;
            acc0[qh] = acc0[qh] * alpha + p * kv.x;
            acc1[qh] = acc1[qh] * alpha + p * kv.y;
        }
    }

    #pragma unroll
    for (int qh = 0; qh < 4; ++qh) {
        const int h = hg * 4 + qh;
        float* po = part_out + ((size_t) h * split_k + sp) * 512;
        po[2 * tid] = acc0[qh];
        po[2 * tid + 1] = acc1[qh];
        if (tid == 0) {
            part_m[h * split_k + sp] = m_max[qh];
            part_l[h * split_k + sp] = l_sum[qh];
        }
    }
}

// 1-Warp Zero-__syncthreads() Sigmoid + Bias + Top-8 (n_expert=192 => 6 elems/lane in registers!)
__global__ void k_moe_sigmoid_topk_warp_f32(const float* __restrict__ logits,
                                            const float* __restrict__ bias,
                                            int32_t* __restrict__ out_ids,
                                            float* __restrict__ out_w,
                                            int n_expert, int top_k, float scale) {
    __shared__ float s_sc[256], s_sig[256];
    const int lane = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int e = lane + j * 32;
        if (e < n_expert) {
            const float s = 1.0f / (1.0f + __expf(-__ldg(logits + e)));
            s_sig[e] = s; s_sc[e] = s + (bias ? __ldg(bias + e) : 0.0f);
        } else { s_sig[e] = 0.0f; s_sc[e] = -1e30f; }
    }
    __syncwarp();
    int32_t sel_id[8]; float sel_w[8]; float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_sc = -1e30f; int best_id = 999999;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int e = lane + j * 32;
            const float sc = s_sc[e];
            if (sc > best_sc) { best_sc = sc; best_id = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_sc = __shfl_down_sync(0xffffffffu, best_sc, off);
            const int   o_id = __shfl_down_sync(0xffffffffu, best_id, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_id < best_id)) { best_sc = o_sc; best_id = o_id; }
        }
        const int win = __shfl_sync(0xffffffffu, best_id, 0);
        if (lane == 0) {
            const int w_id = (win >= 0 && win < n_expert) ? win : 0;
            sel_id[k] = w_id; sel_w[k] = s_sig[w_id]; w_sum += s_sig[w_id]; s_sc[w_id] = -1e30f;
        }
        __syncwarp();
    }
    if (lane == 0) {
        const float inv = (w_sum > 1e-12f) ? (scale / w_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) { out_ids[k] = sel_id[k]; out_w[k] = sel_w[k] * inv; }
    }
}

// ==================== Phase 16: Fused GDN Decode + Fast Verify Kernels ====================

// 1. Fused per-head RMSNorm + 2.0 * sigmoid(z) gate (replaces 2 launches with 1!)
// Grid: h_v=32, Block: 128
// Phase 40d: Fused MLA v_b + Sigmoid Gate + Q8_1 Quantize (32 rows/CTA = 1 exact Q8_1 block, 8x fewer s_ctx loads!)
// Grid: (4, 32) = 128 CTAs, Block: 256 threads (8 warps, each warp computes 4 rows)
__global__ void k_mla_vb_gate_q4_k_q8_1_f32(const uint8_t* __restrict__ v_b,      // [32, 128, 2 blocks x 144B]
                                            const float* __restrict__ mla_ctx,    // [32, 512]
                                            const float* __restrict__ mla_gate,   // [32, 128]
                                            float* __restrict__ mla_vout,         // [32, 128]
                                            Q81BlockDev* __restrict__ out_q8_1,   // [32 * 4]
                                            size_t v_b_head_bytes) {
    const int h = blockIdx.y;
    const int blk = blockIdx.x; // 0..3 (32 rows per block)
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;

    __shared__ float s_ctx[512];
    __shared__ float s_out[32];
    for (int i = tid; i < 512; i += 256) s_ctx[i] = __ldg(mla_ctx + h * 512 + i);
    __syncthreads();

    const int base_row = blk * 32;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int loc = warp * 4 + r;
        const int row = base_row + loc;
        const uint8_t* row_ptr = v_b + (size_t) h * v_b_head_bytes + (size_t) row * (2 * 144);
        const float val = dot_q4k_row_warp(row_ptr, s_ctx, 2, lane);
        if (lane == 0) {
            const float g = __ldg(mla_gate + h * 128 + row);
            const float ov = val / (1.0f + __expf(-g));
            mla_vout[h * 128 + row] = ov;
            s_out[loc] = ov;
        }
    }
    __syncthreads();
    if (tid < 32) {
        const float v = s_out[tid];
        float amax = fabsf(v);
        float sum = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum  += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        Q81BlockDev& dst = out_q8_1[h * 4 + blk];
        dst.qs[tid] = (int8_t) __float2int_rn(v * inv_d);
        if (tid == 0) dst.ds = __floats2half2_rn(d, sum);
    }
}


// Phase 40a: Fused 1-tok Conv1D + SiLU + Q/K L2-Norm (replaces 2 launches with 1, float4 w_conv loads, zero Q/K HBM re-read)
// Grid: conv_channels / 128 (64 CTAs = 16 Q + 16 K + 32 V), Block: 128 threads
__global__ void k_ssm_conv1d_silu_qk_l2norm_1tok_f32(float* __restrict__ conv_state,
                                                     const float* __restrict__ qkv_in,
                                                     const float* __restrict__ w_conv,
                                                     float* __restrict__ conv_out,
                                                     int conv_channels,
                                                     int n_qk_heads,
                                                     float eps) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int c   = h * 128 + tid;
    if (c >= conv_channels) return;

    const float s0 = conv_state[0 * conv_channels + c];
    const float s1 = conv_state[1 * conv_channels + c];
    const float s2 = conv_state[2 * conv_channels + c];
    const float s3 = __ldg(qkv_in + c);

    const float4 wc = __ldg(&reinterpret_cast<const float4*>(w_conv)[c]);
    const float acc = s0 * wc.x + s1 * wc.y + s2 * wc.z + s3 * wc.w;
    float v = acc / (1.0f + __expf(-acc));

    conv_state[0 * conv_channels + c] = s1;
    conv_state[1 * conv_channels + c] = s2;
    conv_state[2 * conv_channels + c] = s3;

    if (h < n_qk_heads) {
        float sum = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        __shared__ float smem[4];
        if ((tid & 31) == 0) smem[tid >> 5] = sum;
        __syncthreads();
        if (tid < 32) {
            float t = (tid < 4) ? smem[tid] : 0.0f;
            t += __shfl_down_sync(0xffffffffu, t, 2);
            t += __shfl_down_sync(0xffffffffu, t, 1);
            if (tid == 0) smem[0] = rsqrtf(fmaxf(t, eps * eps));
        }
        __syncthreads();
        v *= smem[0];
    }
    conv_out[c] = v;
}

// Phase 40b: GDN Head RMSNorm + Gate + Fused Q8_1 Quantize (4 warps = 4 exact Q8_1 blocks/head, zero extra syncthreads!)
__global__ void k_gdn_rmsnorm_gate_f32(float* __restrict__ o,        // [h_v, 128] in-place
                                       const float* __restrict__ w,  // [128]
                                       const float* __restrict__ z,  // [h_v, 128]
                                       int head_dim,
                                       float eps,
                                       Q81BlockDev* __restrict__ out_q8_1 = nullptr) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    float* oh = o + (size_t) h * head_dim;
    const float* zh = z + (size_t) h * head_dim;
    const float x = oh[tid];
    float ss = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float smem[4];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 4) ? smem[tid] : 0.0f;
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (tid == 0) smem[0] = rsqrtf(v / (float) head_dim + eps);
    }
    __syncthreads();
    const float val = x * smem[0] * __ldg(w + tid);
    const float out_v = val * (2.0f / (1.0f + __expf(-__ldg(zh + tid))));
    oh[tid] = out_v;
    if (out_q8_1) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float amax = fabsf(out_v);
        float sum = out_v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum  += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        Q81BlockDev& dst = out_q8_1[h * (head_dim >> 5) + warp];
        dst.qs[lane] = (int8_t) __float2int_rn(out_v * inv_d);
        if (lane == 0) dst.ds = __floats2half2_rn(d, sum);
    }
}

// 2. Direct 1-token GDN step reading conv_out directly with qk_head = head / 2 (ZERO repeat_interleave!)
// Grid: (h_v=32, 1, 32), Block: (32, 4) = 128 threads
__global__ void __launch_bounds__(128, 2)
k_gdn_step_1tok_direct_f32(float* __restrict__ state,          // [h_v, 128_col, 128_row]
                           const float* __restrict__ conv_out, // [conv_channels] (q | k | v)
                           const float* __restrict__ gate,     // [h_v] (or alpha_raw if dt_bias != nullptr)
                           const float* __restrict__ beta,     // [h_v] (or beta_raw if dt_bias != nullptr)
                           float* __restrict__ output,         // [h_v * 128]
                           int h_k, int h_v, float scale,
                           const float* __restrict__ dt_bias = nullptr,
                           const float* __restrict__ ssm_a = nullptr) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int c0   = blockIdx.z * 16 + threadIdx.y * 4;
    const int qk_head = head / (h_v / h_k);
    const int key_dim = h_k * 128;

    const float4 qv = reinterpret_cast<const float4*>(conv_out + qk_head * 128)[lane];
    const float4 kv = reinterpret_cast<const float4*>(conv_out + key_dim + qk_head * 128)[lane];
    const float4 vv = *reinterpret_cast<const float4*>(conv_out + 2 * key_dim + head * 128 + c0);
    float g_val, b_val;
    if (dt_bias) {
        const float a = gate[head] + dt_bias[head];
        const float sp = (a > 20.0f) ? a : log1pf(expf(a));
        g_val = expf(ssm_a[head] * sp);
        b_val = 1.0f / (1.0f + expf(-beta[head]));
    } else {
        g_val = __expf(gate[head]);
        b_val = beta[head];
    }

    float4* st4 = reinterpret_cast<float4*>(state + ((size_t) head * 128 + c0) * 128);
    float4 s0 = st4[0 * 32 + lane];
    float4 s1 = st4[1 * 32 + lane];
    float4 s2 = st4[2 * 32 + lane];
    float4 s3 = st4[3 * 32 + lane];

    float kv0 = s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w;
    float kv1 = s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w;
    float kv2 = s2.x * kv.x + s2.y * kv.y + s2.z * kv.z + s2.w * kv.w;
    float kv3 = s3.x * kv.x + s3.y * kv.y + s3.z * kv.z + s3.w * kv.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kv0 += __shfl_xor_sync(0xffffffffu, kv0, off);
        kv1 += __shfl_xor_sync(0xffffffffu, kv1, off);
        kv2 += __shfl_xor_sync(0xffffffffu, kv2, off);
        kv3 += __shfl_xor_sync(0xffffffffu, kv3, off);
    }

    const float d0 = (vv.x - g_val * kv0) * b_val;
    const float d1 = (vv.y - g_val * kv1) * b_val;
    const float d2 = (vv.z - g_val * kv2) * b_val;
    const float d3 = (vv.w - g_val * kv3) * b_val;

    s0 = make_float4(g_val * s0.x + kv.x * d0, g_val * s0.y + kv.y * d0, g_val * s0.z + kv.z * d0, g_val * s0.w + kv.w * d0);
    s1 = make_float4(g_val * s1.x + kv.x * d1, g_val * s1.y + kv.y * d1, g_val * s1.z + kv.z * d1, g_val * s1.w + kv.w * d1);
    s2 = make_float4(g_val * s2.x + kv.x * d2, g_val * s2.y + kv.y * d2, g_val * s2.z + kv.z * d2, g_val * s2.w + kv.w * d2);
    s3 = make_float4(g_val * s3.x + kv.x * d3, g_val * s3.y + kv.y * d3, g_val * s3.z + kv.z * d3, g_val * s3.w + kv.w * d3);

    st4[0 * 32 + lane] = s0;
    st4[1 * 32 + lane] = s1;
    st4[2 * 32 + lane] = s2;
    st4[3 * 32 + lane] = s3;

    float a0 = s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w;
    float a1 = s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w;
    float a2 = s2.x * qv.x + s2.y * qv.y + s2.z * qv.z + s2.w * qv.w;
    float a3 = s3.x * qv.x + s3.y * qv.y + s3.z * qv.z + s3.w * qv.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, off);
        a1 += __shfl_xor_sync(0xffffffffu, a1, off);
        a2 += __shfl_xor_sync(0xffffffffu, a2, off);
        a3 += __shfl_xor_sync(0xffffffffu, a3, off);
    }

    if (lane == 0) {
        *reinterpret_cast<float4*>(output + head * 128 + c0) =
            make_float4(a0 * scale, a1 * scale, a2 * scale, a3 * scale);
    }
}

// 3. Fast 2-launch float4 coalesced Batched Gated RMSNorm for B <= 4 (MTP Verify!)
// Grid: (16, B), Block: 256
__global__ void k_rmsnorm_gate_up_batch_f32(const float* __restrict__ x,       // [B, dim]
                                            const float* __restrict__ weight,  // [dim]
                                            const float* __restrict__ gate_up, // [16, dim]
                                            float* __restrict__ norm_out,      // [B, dim]
                                            float* __restrict__ mid_out,       // [B, 16]
                                            int dim, float eps) {
    const int j = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int n4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) b * dim);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* gu4 = reinterpret_cast<const float4*>(gate_up + (size_t) j * dim);
    float4* no4 = reinterpret_cast<float4*>(norm_out + (size_t) b * dim);

    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    float dot = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 xv = x4[i];
        float4 wv = w4[i];
        float4 nx = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
        if (j == 0) no4[i] = nx;
        float4 gv = gu4[i];
        dot += nx.x * gv.x + nx.y * gv.y + nx.z * gv.z + nx.w * gv.w;
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if ((tid & 31) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) mid_out[(size_t) b * 16 + j] = v / (1.0f + __expf(-v));
    }
}

// Grid: (dim/32, B), Block: 128
__global__ void k_gated_norm_down_apply_vec4_batch_f32(const float* __restrict__ norm_x,
                                                       const float* __restrict__ gate_down,
                                                       const float* __restrict__ mid,
                                                       float* __restrict__ out,
                                                       float* __restrict__ residual_add,
                                                       int dim, float post_scale) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float s_mid[16];
    if (tid < 16) s_mid[tid] = mid[(size_t) b * 16 + tid];
    __syncthreads();

    const int i = blockIdx.x * 32 + (tid >> 2);
    const int sub4 = tid & 3;
    if (i >= dim) return;

    const float4 gd = reinterpret_cast<const float4*>(gate_down + (size_t) i * 16)[sub4];
    const int m0 = sub4 * 4;
    float g = gd.x * s_mid[m0] + gd.y * s_mid[m0 + 1] + gd.z * s_mid[m0 + 2] + gd.w * s_mid[m0 + 3];
    g += __shfl_down_sync(0xffffffffu, g, 2);
    g += __shfl_down_sync(0xffffffffu, g, 1);

    if (sub4 == 0) {
        const size_t idx = (size_t) b * dim + i;
        float val = norm_x[idx] * (2.0f / (1.0f + __expf(-g))) * post_scale;
        if (residual_add) {
            float res = residual_add[idx] + val;
            residual_add[idx] = res;
            if (out && out != residual_add) out[idx] = res;
        } else {
            out[idx] = val;
        }
    }
}

// 4. 4-Head Shared-KV Split-K Batched MLA for MTP Verify (B <= 4): Grid (8, split_k, B), Block 256
__global__ void __launch_bounds__(256, 2)
k_mla_sparse_attn_splitk_4h_batch_dpos_f16(const float* __restrict__ Qcur,
                                           const __half* __restrict__ k_cache,
                                           const int32_t* __restrict__ sel_all,
                                           float* __restrict__ part_out,
                                           float* __restrict__ part_m,
                                           float* __restrict__ part_l,
                                           const int32_t* __restrict__ d_pos0,
                                           int top_k, int split_k, float kq_scale) {
    const int hg = blockIdx.x;    // 0..7
    const int sp = blockIdx.y;    // 0..split_k-1
    const int t  = blockIdx.z;    // 0..B-1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_sel = (sel_all != nullptr) ? top_k : ((*d_pos0) + t + 1);
    const int32_t* sel_idx = (sel_all != nullptr) ? (sel_all + (size_t) t * top_k) : nullptr;
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    float q0[4], q1[4], qr0[4], qr1[4];
    #pragma unroll
    for (int qh = 0; qh < 4; ++qh) {
        const float* qt = Qcur + ((size_t) t * 32 + hg * 4 + qh) * 576;
        q0[qh] = qt[2 * tid];
        q1[qh] = qt[2 * tid + 1];
        if (tid < 32) {
            qr0[qh] = qt[512 + 2 * tid];
            qr1[qh] = qt[512 + 2 * tid + 1];
        } else {
            qr0[qh] = 0.0f; qr1[qh] = 0.0f;
        }
    }
    float acc0[4], acc1[4], m_max[4], l_sum[4];
    #pragma unroll
    for (int qh = 0; qh < 4; ++qh) {
        acc0[qh] = 0.0f; acc1[qh] = 0.0f; m_max[qh] = -1e30f; l_sum[qh] = 0.0f;
    }
    __shared__ float dot_smem[4][8];

    for (int s = s0; s < s1; ++s) {
        const int pos = sel_idx ? sel_idx[s] : s;
        const __half2* kr2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * 576);
        const float2 kv = __half22float2(kr2[tid]);
        float2 kr = make_float2(0.0f, 0.0f);
        if (tid < 32) kr = __half22float2(kr2[256 + tid]);

        #pragma unroll
        for (int qh = 0; qh < 4; ++qh) {
            float partial = q0[qh] * kv.x + q1[qh] * kv.y + qr0[qh] * kr.x + qr1[qh] * kr.y;
            for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, off);
            if (lane == 0) dot_smem[qh][warp] = partial;
        }
        __syncthreads();
        if (warp < 4) {
            float v = (lane < 8) ? dot_smem[warp][lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) dot_smem[warp][0] = v * kq_scale;
        }
        __syncthreads();
        #pragma unroll
        for (int qh = 0; qh < 4; ++qh) {
            const float logit = dot_smem[qh][0];
            const float next_max = fmaxf(m_max[qh], logit);
            const float alpha = __expf(m_max[qh] - next_max);
            const float p = __expf(logit - next_max);
            l_sum[qh] = l_sum[qh] * alpha + p;
            m_max[qh] = next_max;
            acc0[qh] = acc0[qh] * alpha + p * kv.x;
            acc1[qh] = acc1[qh] * alpha + p * kv.y;
        }
    }
    #pragma unroll
    for (int qh = 0; qh < 4; ++qh) {
        const size_t base = ((size_t) t * 32 + hg * 4 + qh) * split_k + sp;
        float* po = part_out + base * 512;
        po[2 * tid] = acc0[qh];
        po[2 * tid + 1] = acc1[qh];
        if (tid == 0) {
            part_m[base] = m_max[qh];
            part_l[base] = l_sum[qh];
        }
    }
}


// ==================== Phase 17: Fused 9-Expert MoE (Routed-8 + Shared) + 128-Key Flash-Indexer ====================

// 1. Fused Gate+Up+SwiGLU for 8 Routed Experts (k=0..7) + 1 Shared Expert (k=8) in ONE launch!
// Grid: ((n_ff_exp + 3) / 4, 9), Block: 128
// Phase 34a: 128-bit uint4 coalesced Q4_K 9-Expert Gate+Up+SwiGLU (8 threads/row, 16 rows/CTA, block=128)
__global__ void __launch_bounds__(256, 2)
k_moe_q4k_gate_up_swiglu_9exp_f32(const uint8_t* __restrict__ gate_exps,
                                  const uint8_t* __restrict__ up_exps,
                                  const uint8_t* __restrict__ gate_shexp,
                                  const uint8_t* __restrict__ up_shexp,
                                  const void* __restrict__ x_q8_1,
                                  const int32_t* __restrict__ moe_ids,
                                  float* __restrict__ moe_act, // [9, n_ff_exp] (unused if out_q8_1 != nullptr)
                                  int n_embd,
                                  int n_ff_exp,
                                  size_t exp_bytes,
                                  float clamp_exp,
                                  float clamp_sh,
                                  Q81BlockDev* __restrict__ out_q8_1 = nullptr) {
    __shared__ uint32_t s_xq_u32[80 * 9];
    __shared__ float    s_act[32];
    const int n_u32 = (n_embd / 32) * 9;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(x_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += 256) s_xq_u32[i] = xq_u32[i];
    __syncthreads();

    const int row_in_cta = threadIdx.x >> 3; // 0..31
    const int t8         = threadIdx.x & 7;  // 0..7
    const int row        = blockIdx.x * 32 + row_in_cta;
    const int k          = blockIdx.y;       // 0..7 routed, 8 shared
    if (row >= n_ff_exp) return;

    const int n_blocks = n_embd / 256;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const uint8_t* wg_row;
    const uint8_t* wu_row;
    float lim;
    if (k < 8) {
        const int exp_id = moe_ids[k];
        const size_t off = (size_t) exp_id * exp_bytes + (size_t) row * row_bytes;
        wg_row = gate_exps + off;
        wu_row = up_exps + off;
        lim = clamp_exp;
    } else {
        const size_t off = (size_t) row * row_bytes;
        wg_row = gate_shexp + off;
        wu_row = up_shexp + off;
        lim = clamp_sh;
    }

    const Q81BlockDev* sxq = reinterpret_cast<const Q81BlockDev*>(s_xq_u32);
    const int j64    = t8 >> 1;
    const int h16    = t8 & 1;
    const int sub_lo = j64 * 2;
    const int sub_hi = sub_lo + 1;

    float ag = 0.0f, au = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bg = wg_row + (size_t) b * 144;
        const float2 dmg = __half22float2(__ldg(reinterpret_cast<const __half2*>(bg)));
        int scg_lo, mg_lo, scg_hi, mg_hi;
        get_scale_min_k4_dev(sub_lo, bg + 4, scg_lo, mg_lo);
        get_scale_min_k4_dev(sub_hi, bg + 4, scg_hi, mg_hi);
        const uint4 qg = __ldg(reinterpret_cast<const uint4*>(bg + 16 + t8 * 16));

        const uint8_t* bu = wu_row + (size_t) b * 144;
        const float2 dmu = __half22float2(__ldg(reinterpret_cast<const __half2*>(bu)));
        int scu_lo, mu_lo, scu_hi, mu_hi;
        get_scale_min_k4_dev(sub_lo, bu + 4, scu_lo, mu_lo);
        get_scale_min_k4_dev(sub_hi, bu + 4, scu_hi, mu_hi);
        const uint4 qu = __ldg(reinterpret_cast<const uint4*>(bu + 16 + t8 * 16));

        {
            const Q81BlockDev* xb = sxq + b * 8 + sub_lo;
            const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
            const int32_t x0 = xq32[0], x1 = xq32[1], x2 = xq32[2], x3 = xq32[3];
            const float2 dsf = __half22float2(xb->ds);
            int sg = __dp4a((int32_t)(qg.x & 0x0F0F0F0Fu), x0, 0);
            sg = __dp4a((int32_t)(qg.y & 0x0F0F0F0Fu), x1, sg);
            sg = __dp4a((int32_t)(qg.z & 0x0F0F0F0Fu), x2, sg);
            sg = __dp4a((int32_t)(qg.w & 0x0F0F0F0Fu), x3, sg);
            int su = __dp4a((int32_t)(qu.x & 0x0F0F0F0Fu), x0, 0);
            su = __dp4a((int32_t)(qu.y & 0x0F0F0F0Fu), x1, su);
            su = __dp4a((int32_t)(qu.z & 0x0F0F0F0Fu), x2, su);
            su = __dp4a((int32_t)(qu.w & 0x0F0F0F0Fu), x3, su);
            ag += (dmg.x * (float) scg_lo) * dsf.x * (float) sg;
            au += (dmu.x * (float) scu_lo) * dsf.x * (float) su;
            if (h16 == 0) {
                ag -= (dmg.y * (float) mg_lo) * dsf.y;
                au -= (dmu.y * (float) mu_lo) * dsf.y;
            }
        }
        {
            const Q81BlockDev* xb = sxq + b * 8 + sub_hi;
            const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
            const int32_t x0 = xq32[0], x1 = xq32[1], x2 = xq32[2], x3 = xq32[3];
            const float2 dsf = __half22float2(xb->ds);
            int sg = __dp4a((int32_t)((qg.x >> 4) & 0x0F0F0F0Fu), x0, 0);
            sg = __dp4a((int32_t)((qg.y >> 4) & 0x0F0F0F0Fu), x1, sg);
            sg = __dp4a((int32_t)((qg.z >> 4) & 0x0F0F0F0Fu), x2, sg);
            sg = __dp4a((int32_t)((qg.w >> 4) & 0x0F0F0F0Fu), x3, sg);
            int su = __dp4a((int32_t)((qu.x >> 4) & 0x0F0F0F0Fu), x0, 0);
            su = __dp4a((int32_t)((qu.y >> 4) & 0x0F0F0F0Fu), x1, su);
            su = __dp4a((int32_t)((qu.z >> 4) & 0x0F0F0F0Fu), x2, su);
            su = __dp4a((int32_t)((qu.w >> 4) & 0x0F0F0F0Fu), x3, su);
            ag += (dmg.x * (float) scg_hi) * dsf.x * (float) sg;
            au += (dmu.x * (float) scu_hi) * dsf.x * (float) su;
            if (h16 == 0) {
                ag -= (dmg.y * (float) mg_hi) * dsf.y;
                au -= (dmu.y * (float) mu_hi) * dsf.y;
            }
        }
    }

    ag += __shfl_down_sync(0xffffffffu, ag, 4);
    ag += __shfl_down_sync(0xffffffffu, ag, 2);
    ag += __shfl_down_sync(0xffffffffu, ag, 1);
    au += __shfl_down_sync(0xffffffffu, au, 4);
    au += __shfl_down_sync(0xffffffffu, au, 2);
    au += __shfl_down_sync(0xffffffffu, au, 1);
    if (t8 == 0) {
        float gc = fminf(ag, lim);
        float uc = fmaxf(-lim, fminf(lim, au));
        const float ov = (gc / (1.0f + __expf(-gc))) * uc;
        if (out_q8_1) {
            s_act[row_in_cta] = ov;
        } else {
            moe_act[(size_t) k * n_ff_exp + row] = ov;
        }
    }
    if (out_q8_1) {
        __syncthreads();
        if (threadIdx.x < 32) {
            const float v = s_act[threadIdx.x];
            float amax = fabsf(v);
            float sum  = v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                sum  += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            const float d = amax / 127.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            Q81BlockDev& dst = out_q8_1[k * (n_ff_exp >> 5) + blockIdx.x];
            dst.qs[threadIdx.x] = (int8_t) __float2int_rn(v * inv_d);
            if (threadIdx.x == 0) dst.ds = __floats2half2_rn(d, sum);
        }
    }
}

// Phase 43a: Lossless Multi-Output 128-bit uint4 Q4_K GEMV sharing one Q8_1 input in SMEM!
// Fuses 2-way (GDN qkv+gate, -24 launches/tok) and 5-way (MLA gate+q_a+kv_a+idx_k+idx_proj, -32 launches/tok)!
// Phase 44b: Fast 16-bit ldg_u2_align2 SMEM Q6_K GEMV (8 warps = 8 rows/CTA, 8x fewer Q8_1 reads!)
// Phase 55a: Zero-overfetch 16-thread Q6_K dot product (loads every ql & qh byte ONCE, 2.67x less L1 traffic!)
__device__ __forceinline__ uint32_t ldg_u32_align2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    const uint32_t lo = (uint32_t) __ldg(p16);
    const uint32_t hi = (uint32_t) __ldg(p16 + 1);
    return lo | (hi << 16);
}

__device__ __forceinline__ float dot_q6k_q81_t16_noreduce(const uint8_t* __restrict__ row_ptr,
                                                          const Q81BlockDev* __restrict__ x_q8,
                                                          int n_blocks,
                                                          int t16) {
    const int n = t16 >> 3;        // 0 or 1
    const int g = t16 & 7;         // 0..7 (4 elems x 4 qu = 16 elems/thread)
    const int half16 = g >> 2;     // 0 or 1
    const int sc_base = 8 * n + half16;
    const int b_base = 4 * n;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 210;
        const float d = h2f_u8(blk + 208);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + sc_base;

        const uint32_t qlo = ldg_u32_align2(blk + 64 * n + 4 * g);
        const uint32_t qhi = ldg_u32_align2(blk + 64 * n + 32 + 4 * g);
        const uint32_t qh  = ldg_u32_align2(blk + 128 + 32 * n + 4 * g);

        const Q81BlockDev* xb = x_q8 + b * 8 + b_base;
        float b_acc = 0.0f;
        {
            const int32_t v = (int32_t) ((qlo & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
            const int32_t x = *reinterpret_cast<const int32_t*>(xb[0].qs + 4 * g);
            b_acc += (float) sc[0] * __low2float(xb[0].ds) * (float) (__dp4a(v, x, 0) - __dp4a(0x20202020, x, 0));
        }
        {
            const int32_t v = (int32_t) ((qhi & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
            const int32_t x = *reinterpret_cast<const int32_t*>(xb[1].qs + 4 * g);
            b_acc += (float) sc[2] * __low2float(xb[1].ds) * (float) (__dp4a(v, x, 0) - __dp4a(0x20202020, x, 0));
        }
        {
            const int32_t v = (int32_t) (((qlo >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
            const int32_t x = *reinterpret_cast<const int32_t*>(xb[2].qs + 4 * g);
            b_acc += (float) sc[4] * __low2float(xb[2].ds) * (float) (__dp4a(v, x, 0) - __dp4a(0x20202020, x, 0));
        }
        {
            const int32_t v = (int32_t) (((qhi >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
            const int32_t x = *reinterpret_cast<const int32_t*>(xb[3].qs + 4 * g);
            b_acc += (float) sc[6] * __low2float(xb[3].ds) * (float) (__dp4a(v, x, 0) - __dp4a(0x20202020, x, 0));
        }
        acc += d * b_acc;
    }
    return acc;
}

__global__ void __launch_bounds__(256, 2)
k_gemv_q6k_q81_u2_f32(const uint8_t* __restrict__ W,
                      const void* __restrict__ x_q8_1,
                      float* __restrict__ out,
                      int n_in,
                      int n_out) {
    __shared__ uint32_t s_xq_u32[128 * 9];
    const int n_u32 = (n_in / 32) * 9;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(x_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += 256) s_xq_u32[i] = xq_u32[i];
    __syncthreads();

    const int r_loc = threadIdx.x >> 4;
    const int t16   = threadIdx.x & 15;
    const int row   = blockIdx.x * 16 + r_loc;
    if (row >= n_out) return;

    const int n_blocks = n_in / 256;
    const uint8_t* w_row = W + (size_t) row * ((size_t) n_blocks * 210);
    float acc = dot_q6k_q81_t16_noreduce(w_row, reinterpret_cast<const Q81BlockDev*>(s_xq_u32), n_blocks, t16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (t16 == 0) out[row] = acc;
}

// Phase 43a: Lossless Multi-Output 128-bit uint4 Q4_K GEMV sharing one Q8_1 input in SMEM!
// Fuses 2-way (GDN qkv+gate, -24 launches/tok) and 5-way (MLA gate+q_a+kv_a+idx_k+idx_proj, -32 launches/tok)!
// Phase 44b: Fast 16-bit ldg_u2_align2 SMEM Q6_K GEMV (8 warps = 8 rows/CTA, 8x fewer Q8_1 reads!)
struct MultiQ4kDesc {
    int            n_mats;
    const uint8_t* w[5];
    float*         out[5];
    int            rows[5];
    int            cum_rows[6];
};

__global__ void __launch_bounds__(128, 4)
k_gemv_q4k_q81_multi_f32(MultiQ4kDesc desc,
                         const void* __restrict__ x_q8_1,
                         int n_in) {
    __shared__ uint32_t s_xq_u32[80 * 9];
    const int n_u32 = (n_in / 32) * 9;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(x_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += 128) s_xq_u32[i] = xq_u32[i];
    __syncthreads();

    const int row_in_cta = threadIdx.x >> 3; // 0..15
    const int t8         = threadIdx.x & 7;  // 0..7
    const int g_row      = blockIdx.x * 16 + row_in_cta;
    if (g_row >= desc.cum_rows[desc.n_mats]) return;

    int m_idx = 0;
    #pragma unroll
    for (int m = 1; m < 5; ++m) {
        if (m < desc.n_mats && g_row >= desc.cum_rows[m]) m_idx = m;
    }
    const int row = g_row - desc.cum_rows[m_idx];
    const int n_blocks = n_in / 256;
    const uint8_t* w_row = desc.w[m_idx] + (size_t) row * ((size_t) n_blocks * 144);
    const Q81BlockDev* sxq = reinterpret_cast<const Q81BlockDev*>(s_xq_u32);

    const int j64    = t8 >> 1;
    const int h16    = t8 & 1;
    const int sub_lo = j64 * 2;
    const int sub_hi = sub_lo + 1;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w_row + (size_t) b * 144;
        const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
        int sc_lo, m_lo, sc_hi, m_hi;
        get_scale_min_k4_dev(sub_lo, blk + 4, sc_lo, m_lo);
        get_scale_min_k4_dev(sub_hi, blk + 4, sc_hi, m_hi);
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(blk + 16 + t8 * 16));
        {
            const Q81BlockDev* xb = sxq + b * 8 + sub_lo;
            const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
            const float2 dsf = __half22float2(xb->ds);
            int s = __dp4a((int32_t)(q.x & 0x0F0F0F0Fu), xq32[0], 0);
            s = __dp4a((int32_t)(q.y & 0x0F0F0F0Fu), xq32[1], s);
            s = __dp4a((int32_t)(q.z & 0x0F0F0F0Fu), xq32[2], s);
            s = __dp4a((int32_t)(q.w & 0x0F0F0F0Fu), xq32[3], s);
            acc += (dm.x * (float) sc_lo) * dsf.x * (float) s;
            if (h16 == 0) acc -= (dm.y * (float) m_lo) * dsf.y;
        }
        {
            const Q81BlockDev* xb = sxq + b * 8 + sub_hi;
            const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
            const float2 dsf = __half22float2(xb->ds);
            int s = __dp4a((int32_t)((q.x >> 4) & 0x0F0F0F0Fu), xq32[0], 0);
            s = __dp4a((int32_t)((q.y >> 4) & 0x0F0F0F0Fu), xq32[1], s);
            s = __dp4a((int32_t)((q.z >> 4) & 0x0F0F0F0Fu), xq32[2], s);
            s = __dp4a((int32_t)((q.w >> 4) & 0x0F0F0F0Fu), xq32[3], s);
            acc += (dm.x * (float) sc_hi) * dsf.x * (float) s;
            if (h16 == 0) acc -= (dm.y * (float) m_hi) * dsf.y;
        }
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (t8 == 0) desc.out[m_idx][row] = acc;
}

// Phase 34b: 128-bit uint4 coalesced Q4_K 9-Expert Down+Combine (8 threads/row, 16 rows/CTA, 8x less act_q8_1 traffic!)
__device__ __forceinline__ float dot_q4k_q81_t8(const uint8_t* __restrict__ row_ptr,
                                                const Q81BlockDev* __restrict__ x_q8,
                                                int n_blocks, int t8) {
    const int j64    = t8 >> 1;
    const int h16    = t8 & 1;
    const int sub_lo = j64 * 2;
    const int sub_hi = sub_lo + 1;
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t) b * 144;
        const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
        int sc_lo, mn_lo, sc_hi, mn_hi;
        get_scale_min_k4_dev(sub_lo, blk + 4, sc_lo, mn_lo);
        get_scale_min_k4_dev(sub_hi, blk + 4, sc_hi, mn_hi);
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(blk + 16 + t8 * 16));
        {
            const Q81BlockDev* xb = x_q8 + b * 8 + sub_lo;
            const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
            int s = __dp4a((int32_t)(q.x & 0x0F0F0F0Fu), xq32[0], 0);
            s = __dp4a((int32_t)(q.y & 0x0F0F0F0Fu), xq32[1], s);
            s = __dp4a((int32_t)(q.z & 0x0F0F0F0Fu), xq32[2], s);
            s = __dp4a((int32_t)(q.w & 0x0F0F0F0Fu), xq32[3], s);
            const float2 dsf = __half22float2(xb->ds);
            acc += (dm.x * (float) sc_lo) * dsf.x * (float) s;
            if (h16 == 0) acc -= (dm.y * (float) mn_lo) * dsf.y;
        }
        {
            const Q81BlockDev* xb = x_q8 + b * 8 + sub_hi;
            const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
            int s = __dp4a((int32_t)((q.x >> 4) & 0x0F0F0F0Fu), xq32[0], 0);
            s = __dp4a((int32_t)((q.y >> 4) & 0x0F0F0F0Fu), xq32[1], s);
            s = __dp4a((int32_t)((q.z >> 4) & 0x0F0F0F0Fu), xq32[2], s);
            s = __dp4a((int32_t)((q.w >> 4) & 0x0F0F0F0Fu), xq32[3], s);
            const float2 dsf = __half22float2(xb->ds);
            acc += (dm.x * (float) sc_hi) * dsf.x * (float) s;
            if (h16 == 0) acc -= (dm.y * (float) mn_hi) * dsf.y;
        }
    }
    return acc;
}

// Phase 47a: 320-CTA (8 rows/CTA, 64 threads = 4 CTAs/SM) + single final reduction (3 shuffles instead of 27!)
__global__ void __launch_bounds__(64, 4)
k_moe_down_combine_9exp_q4k_u4_f32(const uint8_t* __restrict__ down_exps,
                                   const uint8_t* __restrict__ down_shexp,
                                   const void* __restrict__ act_q8_1,
                                   const int32_t* __restrict__ moe_ids,
                                   const float* __restrict__ moe_w,
                                   float* __restrict__ out,
                                   int n_ff_exp,
                                   int n_embd,
                                   size_t exp_bytes) {
    __shared__ uint32_t s_aq_u32[9 * 24 * 9];
    __shared__ int32_t s_ids[8];
    __shared__ float s_w[8];
    const int n_u32 = 9 * (n_ff_exp / 32) * 9;
    const uint32_t* aq_u32 = reinterpret_cast<const uint32_t*>(act_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += 64) s_aq_u32[i] = aq_u32[i];
    if (threadIdx.x < 8) {
        s_ids[threadIdx.x] = moe_ids[threadIdx.x];
        s_w[threadIdx.x] = moe_w[threadIdx.x];
    }
    __syncthreads();

    const int row_in_cta = threadIdx.x >> 3; // 0..7
    const int t8         = threadIdx.x & 7;  // 0..7
    const int row        = blockIdx.x * 8 + row_in_cta;
    if (row >= n_embd) return;

    const int n_blocks = n_ff_exp / 256;
    const int act_stride = n_ff_exp / 32;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const Q81BlockDev* saq = reinterpret_cast<const Q81BlockDev*>(s_aq_u32);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t* rp = down_exps + (size_t) s_ids[k] * exp_bytes + (size_t) row * row_bytes;
        sum += s_w[k] * dot_q4k_q81_t8(rp, saq + k * act_stride, n_blocks, t8);
    }
    sum += dot_q4k_q81_t8(down_shexp + (size_t) row * row_bytes, saq + 8 * act_stride, n_blocks, t8);
    sum += __shfl_down_sync(0xffffffffu, sum, 4);
    sum += __shfl_down_sync(0xffffffffu, sum, 2);
    sum += __shfl_down_sync(0xffffffffu, sum, 1);
    if (t8 == 0) out[row] = sum;
}

// 2. Fused Down+Combine for 8 Routed Experts + 1 Shared Expert (k=8, weight=1.0) in ONE launch!
// 2 warps per row: warp h_id=0 does k=0..3, warp h_id=1 does k=4..7 + k=8 (shared)!
// Grid: ((n_embd + 1) / 2), Block: 128
// Phase 36: 4 rows/CTA (1 warp/row, 2x less act_q8_1 SMEM loads, zero final __syncthreads()!) + 16-bit __ldg Q6_K!
template <int EXP_TYPE, int SH_TYPE>
__global__ void __launch_bounds__(128, 4)
k_moe_down_combine_9exp_f32(const uint8_t* __restrict__ down_exps,
                            const uint8_t* __restrict__ down_shexp,
                            const void* __restrict__ act_q8_1, // [9, n_ff_exp/32]
                            const int32_t* __restrict__ moe_ids,
                            const float* __restrict__ moe_w,
                            float* __restrict__ out,
                            int n_ff_exp,
                            int n_embd,
                            size_t exp_bytes) {
    __shared__ uint32_t s_aq_u32[9 * 24 * 9];
    __shared__ int32_t s_ids[8];
    __shared__ float s_w[8];
    const int n_u32 = 9 * (n_ff_exp / 32) * 9;
    const uint32_t* aq_u32 = reinterpret_cast<const uint32_t*>(act_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += 128) s_aq_u32[i] = aq_u32[i];
    if (threadIdx.x < 8) {
        s_ids[threadIdx.x] = moe_ids[threadIdx.x];
        s_w[threadIdx.x] = moe_w[threadIdx.x];
    }
    __syncthreads();

    const int r_loc = threadIdx.x >> 4; // 0..7 -> 8 rows/CTA (320 CTAs, 2x less s_aq_u32 load!)
    const int t16   = threadIdx.x & 15; // 0..15
    const int row   = blockIdx.x * 8 + r_loc;
    if (row >= n_embd) return;

    const int n_blocks = n_ff_exp / 256;
    const int act_stride = n_ff_exp / 32;
    const size_t exp_blk_b = (EXP_TYPE == 12) ? 144 : 210;
    const size_t sh_blk_b  = (SH_TYPE == 12)  ? 144 : 210;
    const Q81BlockDev* saq = reinterpret_cast<const Q81BlockDev*>(s_aq_u32);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t* rp = down_exps + (size_t) s_ids[k] * exp_bytes + (size_t) row * n_blocks * exp_blk_b;
        const float val = (EXP_TYPE == 12)
            ? ((t16 < 8) ? dot_q4k_q81_t8(rp, saq + k * act_stride, n_blocks, t16) : 0.0f)
            : dot_q6k_q81_t16_noreduce(rp, saq + k * act_stride, n_blocks, t16);
        sum += s_w[k] * val;
    }
    const uint8_t* sp = down_shexp + (size_t) row * n_blocks * sh_blk_b;
    const float sval = (SH_TYPE == 12)
        ? ((t16 < 8) ? dot_q4k_q81_t8(sp, saq + 8 * act_stride, n_blocks, t16) : 0.0f)
        : dot_q6k_q81_t16_noreduce(sp, saq + 8 * act_stride, n_blocks, t16);
    sum += sval;
    sum += __shfl_down_sync(0xffffffffu, sum, 8);
    sum += __shfl_down_sync(0xffffffffu, sum, 4);
    sum += __shfl_down_sync(0xffffffffu, sum, 2);
    sum += __shfl_down_sync(0xffffffffu, sum, 1);
    if (t16 == 0) out[row] = sum;
}

// 3. 2-Tile (128-key) Decode Flash-Indexer WMMA: loads Q[64,128] ONCE per 128 keys!
// Grid: ((seq_cap + 127) / 128), Block: 128
template <int KTILES = 2>
__global__ void __launch_bounds__(128, 2)
k_flash_indexer_wmma_dpos_128k_f16(const __half* __restrict__ idx_q_f16,
                                   const __half* __restrict__ idx_k_f16,
                                   const float* __restrict__ idx_w,
                                   float* __restrict__ scores,
                                   const int32_t* __restrict__ d_pos) {
    using namespace nvcuda;
    const int seq_len = (*d_pos) + 1;
    const int k_base = blockIdx.x * (KTILES * 64);
    if (k_base >= seq_len) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    __shared__ __half sh_q[64][136];
    __shared__ union {
        __half sh_k[64][136];
        float  sh_c[64][68];
    } u;
    __shared__ float sh_w[64];
    __shared__ float sh_red[64];

    // Load Q[64, 128] ONCE and reuse across 2 K-tiles (128 keys)!
    for (int idx = tid; idx < 1024; idx += 128) {
        const int row = idx >> 4;
        const int col = (idx & 15) * 8;
        *reinterpret_cast<int4*>(&sh_q[row][col]) =
            *reinterpret_cast<const int4*>(idx_q_f16 + (size_t) row * 128 + col);
    }
    if (tid < 64) sh_w[tid] = idx_w[tid];
    __syncthreads();

    for (int kt = 0; kt < KTILES; ++kt) {
        const int k0 = k_base + kt * 64;
        if (k0 >= seq_len) break;

        for (int idx = tid; idx < 1024; idx += 128) {
            const int row = idx >> 4;
            const int col = (idx & 15) * 8;
            int4 kv = make_int4(0, 0, 0, 0);
            if (k0 + row < seq_len) {
                kv = *reinterpret_cast<const int4*>(idx_k_f16 + (size_t) (k0 + row) * 128 + col);
            }
            *reinterpret_cast<int4*>(&u.sh_k[row][col]) = kv;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[4];
        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) wmma::fill_fragment(c_frag[nk], 0.0f);

        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::load_matrix_sync(a_frag, &sh_q[warp_id * 16][kk], 136);
            #pragma unroll
            for (int nk = 0; nk < 4; ++nk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, &u.sh_k[nk * 16][kk], 136);
                wmma::mma_sync(c_frag[nk], a_frag, b_frag, c_frag[nk]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            wmma::store_matrix_sync(&u.sh_c[warp_id * 16][nk * 16], c_frag[nk], 68, wmma::mem_row_major);
        }
        __syncthreads();

        const int k_local = tid & 63;
        const int half_id = tid >> 6;
        const int h0 = half_id * 32;
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < 32; ++h) {
            float v = u.sh_c[h0 + h][k_local];
            if (v > 0.0f) sum += sh_w[h0 + h] * v;
        }
        if (half_id == 1) sh_red[k_local] = sum;
        __syncthreads();
        if (half_id == 0 && k0 + k_local < seq_len) {
            scores[k0 + k_local] = sum + sh_red[k_local];
        }
        __syncthreads();
    }
}


// ==================== Phase 18: 4-Col Multi-Token GDN Prefill ====================
// Grid: (h_v=32, 1, 8), Block: (32, 4) = 128 threads -> 16 cols/block (4 cols/warp, 4x Q/K reuse!)
// Phase 34c: 8-token cooperative SMEM prefetch (8x MLP, 4x less q/k HBM traffic!)
__global__ void __launch_bounds__(128, 4)
k_gdn_step_multi_4col_f32(float* __restrict__ state,
                          const float* __restrict__ conv_out,
                          const float* __restrict__ exp_gate,
                          const float* __restrict__ beta,
                          float* __restrict__ output,
                          int conv_channels, int h_k, int h_v, int T, float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int c_base = blockIdx.z * 16;
    const int c0 = c_base + warp * 4;
    const int qk_head = head / (h_v / h_k);
    const int key_dim = h_k * 128;

    float4* st4 = reinterpret_cast<float4*>(state + ((size_t) head * 128 + c0) * 128);
    float4 s0 = st4[0 * 32 + lane];
    float4 s1 = st4[1 * 32 + lane];
    float4 s2 = st4[2 * 32 + lane];
    float4 s3 = st4[3 * 32 + lane];

    __shared__ float4 s_q[8][32];
    __shared__ float4 s_k[8][32];
    __shared__ float4 s_v[8][4];
    __shared__ float  s_g[8];
    __shared__ float  s_b[8];

    const int tb  = tid >> 4; // 0..7 (8 tokens loaded in parallel!)
    const int sub = tid & 15; // 0..15

    for (int t0 = 0; t0 < T; t0 += 8) {
        if (t0 + tb < T) {
            const int t = t0 + tb;
            const float* row = conv_out + (size_t) t * conv_channels;
            const float4* qr4 = reinterpret_cast<const float4*>(row + qk_head * 128);
            const float4* kr4 = reinterpret_cast<const float4*>(row + key_dim + qk_head * 128);
            s_q[tb][sub]      = __ldg(&qr4[sub]);
            s_q[tb][sub + 16] = __ldg(&qr4[sub + 16]);
            s_k[tb][sub]      = __ldg(&kr4[sub]);
            s_k[tb][sub + 16] = __ldg(&kr4[sub + 16]);
            if (sub < 4) {
                s_v[tb][sub] = __ldg(reinterpret_cast<const float4*>(row + 2 * key_dim + head * 128 + c_base + sub * 4));
            }
            if (sub == 0) {
                s_g[tb] = __ldg(&exp_gate[(size_t) t * h_v + head]);
                s_b[tb] = __ldg(&beta[(size_t) t * h_v + head]);
            }
        }
        __syncthreads();

        const int nb = min(8, T - t0);
        #pragma unroll
        for (int bi = 0; bi < nb; ++bi) {
            const float4 qv = s_q[bi][lane];
            const float4 kv = s_k[bi][lane];
            const float4 vv = s_v[bi][warp];
            const float g_val = s_g[bi];
            const float b_val = s_b[bi];

            float kv0 = s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w;
            float kv1 = s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w;
            float kv2 = s2.x * kv.x + s2.y * kv.y + s2.z * kv.z + s2.w * kv.w;
            float kv3 = s3.x * kv.x + s3.y * kv.y + s3.z * kv.z + s3.w * kv.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                kv0 += __shfl_xor_sync(0xffffffffu, kv0, off);
                kv1 += __shfl_xor_sync(0xffffffffu, kv1, off);
                kv2 += __shfl_xor_sync(0xffffffffu, kv2, off);
                kv3 += __shfl_xor_sync(0xffffffffu, kv3, off);
            }

            const float d0 = (vv.x - g_val * kv0) * b_val;
            const float d1 = (vv.y - g_val * kv1) * b_val;
            const float d2 = (vv.z - g_val * kv2) * b_val;
            const float d3 = (vv.w - g_val * kv3) * b_val;

            s0 = make_float4(g_val * s0.x + kv.x * d0, g_val * s0.y + kv.y * d0, g_val * s0.z + kv.z * d0, g_val * s0.w + kv.w * d0);
            s1 = make_float4(g_val * s1.x + kv.x * d1, g_val * s1.y + kv.y * d1, g_val * s1.z + kv.z * d1, g_val * s1.w + kv.w * d1);
            s2 = make_float4(g_val * s2.x + kv.x * d2, g_val * s2.y + kv.y * d2, g_val * s2.z + kv.z * d2, g_val * s2.w + kv.w * d2);
            s3 = make_float4(g_val * s3.x + kv.x * d3, g_val * s3.y + kv.y * d3, g_val * s3.z + kv.z * d3, g_val * s3.w + kv.w * d3);

            float a0 = s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w;
            float a1 = s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w;
            float a2 = s2.x * qv.x + s2.y * qv.y + s2.z * qv.z + s2.w * qv.w;
            float a3 = s3.x * qv.x + s3.y * qv.y + s3.z * qv.z + s3.w * qv.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, off);
                a1 += __shfl_xor_sync(0xffffffffu, a1, off);
                a2 += __shfl_xor_sync(0xffffffffu, a2, off);
                a3 += __shfl_xor_sync(0xffffffffu, a3, off);
            }

            if (lane == 0) {
                float* oh = output + ((size_t) (t0 + bi) * h_v + head) * 128 + c0;
                *reinterpret_cast<float4*>(oh) = make_float4(a0 * scale, a1 * scale, a2 * scale, a3 * scale);
            }
        }
        __syncthreads();
    }

    st4[0 * 32 + lane] = s0;
    st4[1 * 32 + lane] = s1;
    st4[2 * 32 + lane] = s2;
    st4[3 * 32 + lane] = s3;
}

// Phase 19: Fused 9-Expert Gate+Up+SwiGLU+Q8_1 Quantization in ONE launch!
// Eliminates moe_act HBM write/read + 31 k_quantize_q8_1_batch_f32 launches + 8x fewer s_xq loads!
// Grid: (n_ff_exp / 32 = 24, 9), Block: 256 (8 warps, each warp computes 4 rows -> 32 rows = 1 Q8_1 block)
__global__ void __launch_bounds__(256, 2)
k_moe_q4k_gate_up_swiglu_q81_9exp(const uint8_t* __restrict__ gate_exps,
                                  const uint8_t* __restrict__ up_exps,
                                  const uint8_t* __restrict__ gate_shexp,
                                  const uint8_t* __restrict__ up_shexp,
                                  const void* __restrict__ x_q8_1,
                                  const int32_t* __restrict__ moe_ids,
                                  Q81BlockDev* __restrict__ moe_act_q8_1, // [9 * (n_ff_exp/32)]
                                  int n_embd,
                                  int n_ff_exp,
                                  size_t exp_bytes,
                                  float clamp_exp,
                                  float clamp_sh) {
    __shared__ uint32_t s_xq_u32[80 * 9];
    __shared__ float s_act[32];
    const int n_u32 = (n_embd / 32) * 9;
    const uint32_t* xq_u32 = reinterpret_cast<const uint32_t*>(x_q8_1);
    for (int i = threadIdx.x; i < n_u32; i += 256) s_xq_u32[i] = xq_u32[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int blk32 = blockIdx.x;       // 0..23
    const int k     = blockIdx.y;       // 0..7 routed, 8 shared

    const int n_blocks = n_embd / 256;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const uint8_t* wg_base;
    const uint8_t* wu_base;
    float lim;
    if (k < 8) {
        const int exp_id = moe_ids[k];
        const size_t eoff = (size_t) exp_id * exp_bytes;
        wg_base = gate_exps + eoff;
        wu_base = up_exps + eoff;
        lim = clamp_exp;
    } else {
        wg_base = gate_shexp;
        wu_base = up_shexp;
        lim = clamp_sh;
    }

    const Q81BlockDev* sxq = reinterpret_cast<const Q81BlockDev*>(s_xq_u32);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_r = warp * 4 + r;
        const int row = blk32 * 32 + local_r;
        const size_t roff = (size_t) row * row_bytes;
        const float g = dot_q4k_q81_warp(wg_base + roff, sxq, n_blocks, lane);
        const float u = dot_q4k_q81_warp(wu_base + roff, sxq, n_blocks, lane);
        if (lane == 0) {
            float gc = fminf(g, lim);
            float uc = fmaxf(-lim, fminf(lim, u));
            s_act[local_r] = (gc / (1.0f + __expf(-gc))) * uc;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float v = s_act[lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax / 127.0f;
        const int q = (d > 0.0f) ? (int) __float2int_rn(v / d) : 0;
        const int qc = max(-127, min(127, q));
        int sum_q = qc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
        Q81BlockDev& dst = moe_act_q8_1[(size_t) k * (n_ff_exp >> 5) + blk32];
        dst.qs[lane] = (int8_t) qc;
        if (lane == 0) dst.ds = __halves2half2(__float2half(d), __float2half((float) sum_q * d));
    }
}


// ==================== Phase 19c: 1-Launch Self-Sync Gated RMSNorm + Fused GDN Alpha/Beta + 96B Router ====================

// 1. 1-Launch Gated RMSNorm (16 blocks x 256 threads, sense-reversing barrier, ZERO gn_norm HBM traffic!)
// Eliminates 129 kernel launches/tok in Decode!
__global__ void __launch_bounds__(256, 1)
k_gated_rmsnorm_1launch_f32(const float* __restrict__ x,
                            const float* __restrict__ weight,
                            const float* __restrict__ gate_up,   // [16, dim]
                            const float* __restrict__ gate_down, // [dim, 16]
                            float* __restrict__ g_mid,           // [16] scratch
                            int* __restrict__ bar,               // [2] sense-reversing barrier (init {0, 0})
                            float* __restrict__ out,
                            float* __restrict__ residual_add,
                            int dim,
                            float eps,
                            float post_scale) {
    const int j = blockIdx.x;    // 0..15
    const int tid = threadIdx.x; // 0..255
    const int n4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* gu4 = reinterpret_cast<const float4*>(gate_up + (size_t) j * dim);

    float4 xr[3];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        if (i < n4) {
            float4 v = __ldg(&x4[i]);
            xr[k] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float smem[16];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v / (float) dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        if (i < n4) {
            float4 xv = xr[k];
            float4 wv = __ldg(&w4[i]);
            float4 gv = __ldg(&gu4[i]);
            dot += (xv.x * inv * wv.x) * gv.x + (xv.y * inv * wv.y) * gv.y
                 + (xv.z * inv * wv.z) * gv.z + (xv.w * inv * wv.w) * gv.w;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if ((tid & 31) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (tid == 0) {
            g_mid[j] = v / (1.0f + __expf(-v));
            __threadfence();
            const int sense = bar[1];
            if (atomicAdd(&bar[0], 1) == 15) {
                bar[0] = 0;
                __threadfence();
                atomicExch(&bar[1], sense ^ 1);
            } else {
                while (atomicAdd(&bar[1], 0) == sense) {}
            }
        }
    }
    __syncthreads();

    if (tid < 16) smem[tid] = g_mid[tid];
    __syncthreads();

    // Phase 2: each of the 16 blocks processes dim/16 elements (4 threads per element, coalesced float4 on gate_down!)
    const int elem_per_blk = dim >> 4; // 160 for 2560, 96 for 1536, 32 for 512
    const int i0 = j * elem_per_blk;
    const int sub4 = tid & 3;
    const int m0 = sub4 * 4;
    for (int local = (tid >> 2); local < elem_per_blk; local += 64) {
        const int i = i0 + local;
        const float4 gd = __ldg(&reinterpret_cast<const float4*>(gate_down + (size_t) i * 16)[sub4]);
        float g = gd.x * smem[m0] + gd.y * smem[m0 + 1] + gd.z * smem[m0 + 2] + gd.w * smem[m0 + 3];
        g += __shfl_down_sync(0xffffffffu, g, 2);
        g += __shfl_down_sync(0xffffffffu, g, 1);
        if (sub4 == 0) {
            const float nx = __ldg(&x[i]) * inv * __ldg(&weight[i]);
            const float val = nx * (2.0f / (1.0f + __expf(-g))) * post_scale;
            if (residual_add) {
                const float res = residual_add[i] + val;
                residual_add[i] = res;
                if (out && out != residual_add) out[i] = res;
            } else {
                out[i] = val;
            }
        }
    }
}

// 2. Fused GDN alpha + beta Q4_K GEMV + softplus/sigmoid in ONE launch! (32 blocks x 64 threads)
__global__ void k_gdn_alpha_beta_q4k_fused_f32(const uint8_t* __restrict__ w_alpha,
                                               const uint8_t* __restrict__ w_beta,
                                               const void* __restrict__ x_q8_1,
                                               const float* __restrict__ dt_bias,
                                               const float* __restrict__ ssm_a,
                                               float* __restrict__ gdn_gate,
                                               float* __restrict__ gdn_beta,
                                               int n_embd) {
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5; // 0 = alpha, 1 = beta
    const int lane = threadIdx.x & 31;
    const int n_blocks = n_embd / 256;
    const size_t row_bytes = (size_t) n_blocks * 144;
    const Q81BlockDev* xq = reinterpret_cast<const Q81BlockDev*>(x_q8_1);
    if (warp == 0) {
        const float a = dot_q4k_q81_warp(w_alpha + (size_t) h * row_bytes, xq, n_blocks, lane);
        if (lane == 0) {
            const float x = a + dt_bias[h];
            const float sp = (x > 20.0f) ? x : log1pf(__expf(x));
            gdn_gate[h] = ssm_a[h] * sp;
        }
    } else {
        const float b = dot_q4k_q81_warp(w_beta + (size_t) h * row_bytes, xq, n_blocks, lane);
        if (lane == 0) {
            gdn_beta[h] = 1.0f / (1.0f + __expf(-b));
        }
    }
}

// 3. 2-Row/Block Coalesced MoE Router GEMV (96 blocks x 256 threads = 1.2 waves on V100, halves x reads!)
__global__ void k_moe_router_gemv_96b_f32(const float* __restrict__ W,
                                          const float* __restrict__ x,
                                          float* __restrict__ out,
                                          int n_in) {
    const int r0 = blockIdx.x * 2;
    const int tid = threadIdx.x;
    const int n4 = n_in >> 2;
    const float4* w0 = reinterpret_cast<const float4*>(W + (size_t) r0 * n_in);
    const float4* w1 = reinterpret_cast<const float4*>(W + (size_t) (r0 + 1) * n_in);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 xv = __ldg(&x4[i]);
        float4 v0 = __ldg(&w0[i]);
        float4 v1 = __ldg(&w1[i]);
        acc0 += v0.x * xv.x + v0.y * xv.y + v0.z * xv.z + v0.w * xv.w;
        acc1 += v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
    }
    __shared__ float s0[8], s1[8];
    if ((tid & 31) == 0) { s0[tid >> 5] = acc0; s1[tid >> 5] = acc1; }
    __syncthreads();
    if (tid < 32) {
        float v0 = (tid < 8) ? s0[tid] : 0.0f;
        float v1 = (tid < 8) ? s1[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, off);
            v1 += __shfl_down_sync(0xffffffffu, v1, off);
        }
        if (tid == 0) { out[r0] = v0; out[r0 + 1] = v1; }
    }
}


// ==================== Phase 20: Fused Flash-MLA-Sparse WMMA (ZERO pf_kv_gather / pf_mla_scores HBM traffic!) ====================
// Grid: (sub_T), Block: 256 (8 warps), Dynamic Shared Memory: 87,040 B (< 96 KB V100 limit)
// Replaces: k_f32_to_f16 + k_gather_kv_sparse_f16_fast + Score GEMM + Softmax + Context GEMM in 1 launch!
__global__ void __launch_bounds__(256, 1)
k_flash_mla_sparse_wmma_f16(const float* __restrict__ Qcur,      // [sub_T, 32, 576]
                            const __half* __restrict__ kv_cache, // [max_ctx, 576]
                            const int32_t* __restrict__ sel_idx, // [sub_T, top_k]
                            float* __restrict__ out_ctx,         // [sub_T, 32, 512]
                            int top_k,
                            float kq_scale) {
    using namespace nvcuda;
    extern __shared__ char smem_raw[];
    __half* sh_q     = reinterpret_cast<__half*>(smem_raw);                         // 32 * 584 * 2 = 37,376 B
    __half* sh_kv    = sh_q + 32 * 584;                                             // 32 * 584 * 2 = 37,376 B
    float*  sh_s0    = reinterpret_cast<float*>(sh_kv + 32 * 584);                  // 32 * 36  * 4 =  4,608 B
    float*  sh_s1    = sh_s0 + 32 * 36;                                             // 32 * 36  * 4 =  4,608 B
    __half* sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);                  // 32 * 40  * 2 =  2,560 B
    float*  sh_m     = reinterpret_cast<float*>(sh_p + 32 * 40);                    // 32 * 4       =    128 B
    float*  sh_l     = sh_m + 32;                                                   // 32 * 4       =    128 B
    float*  sh_alpha = sh_l + 32;                                                   // 32 * 4       =    128 B
    int32_t* sh_idx  = reinterpret_cast<int32_t*>(sh_alpha + 32);                   // 32 * 4       =    128 B

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    // 1. Load Q[32, 576] (FP32 -> FP16) into sh_q[32][584] ONCE
    const float* q_src = Qcur + (size_t) t * 32 * 576;
    #pragma unroll
    for (int r = warp_id; r < 32; r += 8) {
        const float4* qs4 = reinterpret_cast<const float4*>(q_src + r * 576);
        __half2* qd2 = reinterpret_cast<__half2*>(sh_q + r * 584);
        #pragma unroll
        for (int c = lane; c < 144; c += 32) {
            const float4 v = qs4[c];
            qd2[2 * c]     = __halves2half2(__float2half(v.x), __float2half(v.y));
            qd2[2 * c + 1] = __halves2half2(__float2half(v.z), __float2half(v.w));
        }
    }
    if (tid < 32) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    // Output accumulators in registers: each warp owns m_tile (0 or 1) and 8 V-tiles (128 dims)
    const int m_tile = warp_id >> 2;  // 0 or 1
    const int v_grp  = warp_id & 3;   // 0..3
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) wmma::fill_fragment(o_frag[vt], 0.0f);

    // Exact sm_70 WMMA 16x16x16 accumulator row mapping (verified on V100)
    const int r0 = m_tile * 16 + (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;

    // Score GEMM warp assignment (all 8 warps active: 4 tiles x split-K=2 along 576!)
    const int sm_tile = (warp_id >> 1) & 1;
    const int sn_tile = warp_id & 1;
    const int sk_half = warp_id >> 2; // 0 -> [0..288), 1 -> [288..576)

    const int32_t* sel_t = sel_idx + (size_t) t * top_k;

    // Phase 52a: Prologue load tile k0 = 0 directly (no sh_idx sync!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = warp_id + i * 8;
        const int pos = __ldg(sel_t + r);
        const int4* src4 = reinterpret_cast<const int4*>(kv_cache + (size_t) pos * 576);
        int4* dst4 = reinterpret_cast<int4*>(sh_kv + r * 584);
        dst4[lane] = __ldg(src4 + lane);
        dst4[lane + 32] = __ldg(src4 + lane + 32);
        if (lane < 8) dst4[lane + 64] = __ldg(src4 + lane + 64);
    }
    __syncthreads();

    for (int k0 = 0; k0 < top_k; k0 += 32) {
        // Phase 52a: Prefetch NEXT tile (k0 + 32) from HBM2 into registers BEFORE Score/Context WMMA!
        const int knext = k0 + 32;
        const bool has_next = (knext < top_k);
        int4 pf0[4], pf1[4], pf2[4];
        if (has_next) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = warp_id + i * 8;
                const int pos = __ldg(sel_t + knext + r);
                const int4* src4 = reinterpret_cast<const int4*>(kv_cache + (size_t) pos * 576);
                pf0[i] = __ldg(src4 + lane);
                pf1[i] = __ldg(src4 + lane + 32);
                if (lane < 8) pf2[i] = __ldg(src4 + lane + 64);
            }
        }

        // Phase 53a: Direct PTX HMMA.884 + LDS.128 Score GEMM S[32,32] = Q[32,576] @ K[32,576]^T
        {
            const int qa_row = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 3);
            const int kb_row = ((lane & 16) >> 2) + (lane & 8) + (lane & 3);
            const int acc_r0 = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 1);
            const int acc_c0 = (lane & 8) + (lane & 2);
            float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int k_start = sk_half * 288;
            const __half* sq_r = sh_q  + (sm_tile * 16 + qa_row) * 584 + k_start;
            const __half* sk_r = sh_kv + (sn_tile * 16 + kb_row) * 584 + k_start;
            #pragma unroll 4
            for (int kk = 0; kk < 288; kk += 8) {
                const uint4 a = *reinterpret_cast<const uint4*>(sq_r + kk);
                const uint4 b = *reinterpret_cast<const uint4*>(sk_r + kk);
                hmma_m8n8k4_rc(s_acc, a.x, a.y, b.x, b.y);
                hmma_m8n8k4_rc(s_acc, a.z, a.w, b.z, b.w);
            }
            float* s_dst = (sk_half == 0) ? sh_s0 : sh_s1;
            const int sr0 = sm_tile * 16 + acc_r0;
            const int sr1 = sr0 + 2;
            const int sc0 = sn_tile * 16 + acc_c0;
            const int sc1 = sc0 + 4;
            *reinterpret_cast<float2*>(s_dst + sr0 * 36 + sc0) = make_float2(s_acc[0], s_acc[1]);
            *reinterpret_cast<float2*>(s_dst + sr0 * 36 + sc1) = make_float2(s_acc[4], s_acc[5]);
            *reinterpret_cast<float2*>(s_dst + sr1 * 36 + sc0) = make_float2(s_acc[2], s_acc[3]);
            *reinterpret_cast<float2*>(s_dst + sr1 * 36 + sc1) = make_float2(s_acc[6], s_acc[7]);
        }
        __syncthreads();

        // 2c. Online Softmax (8 threads per head row h=0..31, 4 cols per thread)
        {
            const int h = tid >> 3;
            const int sub = tid & 7;
            const int c = sub * 4;
            const float v0 = (sh_s0[h * 36 + c + 0] + sh_s1[h * 36 + c + 0]) * kq_scale;
            const float v1 = (sh_s0[h * 36 + c + 1] + sh_s1[h * 36 + c + 1]) * kq_scale;
            const float v2 = (sh_s0[h * 36 + c + 2] + sh_s1[h * 36 + c + 2]) * kq_scale;
            const float v3 = (sh_s0[h * 36 + c + 3] + sh_s1[h * 36 + c + 3]) * kq_scale;
            float rmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = __expf(m_old - m_new);
            const float p0 = __expf(v0 - m_new);
            const float p1 = __expf(v1 - m_new);
            const float p2 = __expf(v2 - m_new);
            const float p3 = __expf(v3 - m_new);

            *reinterpret_cast<__half2*>(sh_p + h * 40 + c)     = __halves2half2(__float2half(p0), __float2half(p1));
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c + 2) = __halves2half2(__float2half(p2), __float2half(p3));

            float rl = p0 + p1 + p2 + p3;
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

        // 2d. Rescale O accumulators & Context GEMM O += P[32, 32] @ V[32, 512]
        const float a0 = sh_alpha[r0];
        const float a1 = sh_alpha[r1];
        #pragma unroll
        for (int vt = 0; vt < 8; ++vt) {
            o_frag[vt].x[0] *= a0; o_frag[vt].x[1] *= a0; o_frag[vt].x[4] *= a0; o_frag[vt].x[5] *= a0;
            o_frag[vt].x[2] *= a1; o_frag[vt].x[3] *= a1; o_frag[vt].x[6] *= a1; o_frag[vt].x[7] *= a1;
        }
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
            wmma::load_matrix_sync(pa, sh_p + (m_tile * 16) * 40 + kk, 40);
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, sh_kv + kk * 584 + (v_grp * 8 + vt) * 16, 584);
                wmma::mma_sync(o_frag[vt], pa, vb, o_frag[vt]);
            }
        }
        if (has_next) {
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = warp_id + i * 8;
                int4* dst4 = reinterpret_cast<int4*>(sh_kv + r * 584);
                dst4[lane] = pf0[i];
                dst4[lane + 32] = pf1[i];
                if (lane < 8) dst4[lane + 64] = pf2[i];
            }
            __syncthreads();
        }
    }

    // 3. Final normalize & store O[32, 512] directly to out_ctx[t, 32, 512]
    const float inv0 = 1.0f / sh_l[r0];
    const float inv1 = 1.0f / sh_l[r1];
    float* out_t = out_ctx + (size_t) t * 32 * 512 + (m_tile * 16) * 512;
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) {
        o_frag[vt].x[0] *= inv0; o_frag[vt].x[1] *= inv0; o_frag[vt].x[4] *= inv0; o_frag[vt].x[5] *= inv0;
        o_frag[vt].x[2] *= inv1; o_frag[vt].x[3] *= inv1; o_frag[vt].x[6] *= inv1; o_frag[vt].x[7] *= inv1;
        wmma::store_matrix_sync(out_t + (v_grp * 8 + vt) * 16, o_frag[vt], 512, wmma::mem_row_major);
    }
}


// Phase 21: SwiGLU + clamp -> FP16 for fused [M, 2*n_ff] Gate+Up GEMM output!
__global__ void k_swiglu_interleaved_clamp_to_f16(const float* __restrict__ gu, // [M, 2*n_ff]
                                                  __half* __restrict__ out_f16, // [M, n_ff]
                                                  int M, int n_ff, float lim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M * n_ff;
    if (idx >= tot) return;
    const int m = idx / n_ff;
    const int j = idx - m * n_ff;
    const float* row = gu + (size_t) m * (2 * n_ff);
    float g = fminf(row[j], lim);
    float u = fmaxf(-lim, fminf(lim, row[n_ff + j]));
    out_f16[idx] = __float2half((g / (1.0f + __expf(-g))) * u);
}


// ==================== Phase 23: Expert-Deduplicated + Fused Shared Expert Batched MoE (B <= 4, CUDA Graph Safe!) ====================

// 1. Build deduplicated expert table across B tokens (1 warp, < 1 us, ZERO CPU sync!)
template <int B>
__global__ void k_moe_dedup_build_b4(const int32_t* __restrict__ moe_ids,  // [B, 8]
                                     const float* __restrict__ moe_w,      // [B, 8]
                                     int32_t* __restrict__ uniq_exp,       // [8*B]
                                     uint32_t* __restrict__ uniq_mask,     // [8*B]
                                     int8_t* __restrict__ uniq_slot,       // [8*B, 8]
                                     float* __restrict__ uniq_w) {         // [8*B, 8]
    if (threadIdx.x != 0) return;
    int32_t u_exp[64];
    uint32_t u_mask[64];
    const int max_u = 8 * B;
    int n_u = 0;
    for (int m = 0; m < B; ++m) {
        for (int k = 0; k < 8; ++k) {
            const int32_t eid = moe_ids[m * 8 + k];
            const float w = moe_w[m * 8 + k];
            int found = -1;
            for (int u = 0; u < n_u; ++u) {
                if (u_exp[u] == eid) { found = u; break; }
            }
            if (found < 0) {
                found = n_u++;
                u_exp[found] = eid;
                u_mask[found] = 0u;
                for (int j = 0; j < B; ++j) {
                    uniq_slot[found * 8 + j] = -1;
                    uniq_w[found * 8 + j] = 0.0f;
                }
            }
            u_mask[found] |= (1u << m);
            uniq_slot[found * 8 + m] = (int8_t) k;
            uniq_w[found * 8 + m] = w;
        }
    }
    for (int u = 0; u < max_u; ++u) {
        uniq_exp[u] = (u < n_u) ? u_exp[u] : 0;
        uniq_mask[u] = (u < n_u) ? u_mask[u] : 0u;
    }
}

// 2. Expert-Deduplicated Gate+Up+SwiGLU for B <= 4 + Shared Expert (u == 8*B) in ONE launch!
// Reads each unique expert's gate & up weights ONCE from HBM and reuses across all tokens sharing it!
// Grid: ((n_ff_exp + 3) / 4, 8*B + 1), Block: 128
// Phase 32c (1Cat PR #268): 128-bit uint4 coalesced Q4_K MoE Gate+Up (8 threads/row, 16 rows/CTA, block=128)!
template <int B>
__global__ void k_moe_q4k_gate_up_swiglu_dedup_b4(const uint8_t* __restrict__ gate_exps,
                                                  const uint8_t* __restrict__ up_exps,
                                                  const uint8_t* __restrict__ gate_shexp,
                                                  const uint8_t* __restrict__ up_shexp,
                                                  const Q81BlockDev* __restrict__ x_q8, // [B, n_embd/32]
                                                  const int32_t* __restrict__ uniq_exp,
                                                  const uint32_t* __restrict__ uniq_mask,
                                                  const int8_t* __restrict__ uniq_slot,
                                                  float* __restrict__ moe_act,          // [B, 9, n_ff_exp]
                                                  int n_embd,
                                                  int n_ff_exp,
                                                  size_t exp_bytes,
                                                  float clamp_exp,
                                                  float clamp_sh) {
    const int u = blockIdx.y;
    const bool is_sh = (u == 8 * B);
    const uint32_t mask = is_sh ? ((1u << B) - 1u) : uniq_mask[u];
    if (mask == 0u) return; // Deduplicated away -> ZERO HBM reads!

    const int row_in_cta = threadIdx.x >> 3; // 0..15
    const int t8         = threadIdx.x & 7;  // 0..7
    const int row        = blockIdx.x * 16 + row_in_cta;
    const int n_blocks   = n_embd / 256;
    const int x_stride   = n_embd / 32;

    // Cache only active tokens' x_q8 in shared memory, reused across 16 rows!
    __shared__ uint32_t s_xq_u32[B * 80 * 9];
    const int n_u32_tok = x_stride * 9;
    #pragma unroll
    for (int m = 0; m < B; ++m) {
        if (!((mask >> m) & 1u)) continue;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8 + m * x_stride);
        uint32_t* dst = s_xq_u32 + m * n_u32_tok;
        for (int i = threadIdx.x; i < n_u32_tok; i += 128) dst[i] = src[i];
    }
    __syncthreads();
    if (row >= n_ff_exp) return;
    const Q81BlockDev* sx_q8 = reinterpret_cast<const Q81BlockDev*>(s_xq_u32);
    const size_t row_bytes = (size_t) n_blocks * 144;

    const uint8_t* wg_row;
    const uint8_t* wu_row;
    float lim;
    if (!is_sh) {
        const int exp_id = uniq_exp[u];
        const size_t off = (size_t) exp_id * exp_bytes + (size_t) row * row_bytes;
        wg_row = gate_exps + off;
        wu_row = up_exps + off;
        lim = clamp_exp;
    } else {
        const size_t off = (size_t) row * row_bytes;
        wg_row = gate_shexp + off;
        wu_row = up_shexp + off;
        lim = clamp_sh;
    }

    const int j64    = t8 >> 1;
    const int h16    = t8 & 1;
    const int sub_lo = j64 * 2;
    const int sub_hi = sub_lo + 1;

    float ag[B], au[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bg = wg_row + (size_t) b * 144;
        const float2 dmg = __half22float2(__ldg(reinterpret_cast<const __half2*>(bg)));
        int scg_lo, mg_lo, scg_hi, mg_hi;
        get_scale_min_k4_dev(sub_lo, bg + 4, scg_lo, mg_lo);
        get_scale_min_k4_dev(sub_hi, bg + 4, scg_hi, mg_hi);
        const float dg_sc_lo = dmg.x * (float) scg_lo, dming_lo = dmg.y * (float) mg_lo;
        const float dg_sc_hi = dmg.x * (float) scg_hi, dming_hi = dmg.y * (float) mg_hi;
        const uint4 qg = __ldg(reinterpret_cast<const uint4*>(bg + 16 + t8 * 16));

        const uint8_t* bu = wu_row + (size_t) b * 144;
        const float2 dmu = __half22float2(__ldg(reinterpret_cast<const __half2*>(bu)));
        int scu_lo, mu_lo, scu_hi, mu_hi;
        get_scale_min_k4_dev(sub_lo, bu + 4, scu_lo, mu_lo);
        get_scale_min_k4_dev(sub_hi, bu + 4, scu_hi, mu_hi);
        const float du_sc_lo = dmu.x * (float) scu_lo, dminu_lo = dmu.y * (float) mu_lo;
        const float du_sc_hi = dmu.x * (float) scu_hi, dminu_hi = dmu.y * (float) mu_hi;
        const uint4 qu = __ldg(reinterpret_cast<const uint4*>(bu + 16 + t8 * 16));

        {
            const int32_t vg0 = (int32_t) (qg.x & 0x0F0F0F0Fu), vg1 = (int32_t) (qg.y & 0x0F0F0F0Fu);
            const int32_t vg2 = (int32_t) (qg.z & 0x0F0F0F0Fu), vg3 = (int32_t) (qg.w & 0x0F0F0F0Fu);
            const int32_t vu0 = (int32_t) (qu.x & 0x0F0F0F0Fu), vu1 = (int32_t) (qu.y & 0x0F0F0F0Fu);
            const int32_t vu2 = (int32_t) (qu.z & 0x0F0F0F0Fu), vu3 = (int32_t) (qu.w & 0x0F0F0F0Fu);
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                if (!((mask >> m) & 1u)) continue;
                const Q81BlockDev* xb = sx_q8 + m * x_stride + b * 8 + sub_lo;
                const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
                const int32_t x0 = xq32[0], x1 = xq32[1], x2 = xq32[2], x3 = xq32[3];
                const float2 dsf = __half22float2(xb->ds);
                int sg = __dp4a(vg0, x0, 0); sg = __dp4a(vg1, x1, sg); sg = __dp4a(vg2, x2, sg); sg = __dp4a(vg3, x3, sg);
                int su = __dp4a(vu0, x0, 0); su = __dp4a(vu1, x1, su); su = __dp4a(vu2, x2, su); su = __dp4a(vu3, x3, su);
                ag[m] += dg_sc_lo * dsf.x * (float) sg;
                au[m] += du_sc_lo * dsf.x * (float) su;
                if (h16 == 0) { ag[m] -= dming_lo * dsf.y; au[m] -= dminu_lo * dsf.y; }
            }
        }
        {
            const int32_t vg0 = (int32_t) ((qg.x >> 4) & 0x0F0F0F0Fu), vg1 = (int32_t) ((qg.y >> 4) & 0x0F0F0F0Fu);
            const int32_t vg2 = (int32_t) ((qg.z >> 4) & 0x0F0F0F0Fu), vg3 = (int32_t) ((qg.w >> 4) & 0x0F0F0F0Fu);
            const int32_t vu0 = (int32_t) ((qu.x >> 4) & 0x0F0F0F0Fu), vu1 = (int32_t) ((qu.y >> 4) & 0x0F0F0F0Fu);
            const int32_t vu2 = (int32_t) ((qu.z >> 4) & 0x0F0F0F0Fu), vu3 = (int32_t) ((qu.w >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                if (!((mask >> m) & 1u)) continue;
                const Q81BlockDev* xb = sx_q8 + m * x_stride + b * 8 + sub_hi;
                const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 16 * h16);
                const int32_t x0 = xq32[0], x1 = xq32[1], x2 = xq32[2], x3 = xq32[3];
                const float2 dsf = __half22float2(xb->ds);
                int sg = __dp4a(vg0, x0, 0); sg = __dp4a(vg1, x1, sg); sg = __dp4a(vg2, x2, sg); sg = __dp4a(vg3, x3, sg);
                int su = __dp4a(vu0, x0, 0); su = __dp4a(vu1, x1, su); su = __dp4a(vu2, x2, su); su = __dp4a(vu3, x3, su);
                ag[m] += dg_sc_hi * dsf.x * (float) sg;
                au[m] += du_sc_hi * dsf.x * (float) su;
                if (h16 == 0) { ag[m] -= dming_hi * dsf.y; au[m] -= dminu_hi * dsf.y; }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        if (!((mask >> m) & 1u)) continue;
        ag[m] += __shfl_down_sync(0xffffffffu, ag[m], 4);
        ag[m] += __shfl_down_sync(0xffffffffu, ag[m], 2);
        ag[m] += __shfl_down_sync(0xffffffffu, ag[m], 1);
        au[m] += __shfl_down_sync(0xffffffffu, au[m], 4);
        au[m] += __shfl_down_sync(0xffffffffu, au[m], 2);
        au[m] += __shfl_down_sync(0xffffffffu, au[m], 1);
        if (t8 == 0) {
            float gc = fminf(ag[m], lim);
            float uc = fmaxf(-lim, fminf(lim, au[m]));
            const int slot = is_sh ? 8 : (int) uniq_slot[u * 8 + m];
            moe_act[((size_t) m * 9 + slot) * n_ff_exp + row] = (gc / (1.0f + __expf(-gc))) * uc;
        }
    }
}

// 3. Expert-Deduplicated Down + Scatter-Add for B <= 4 + Shared Expert (u == 8*B) in ONE launch!
// Reads each unique expert's down weights ONCE from HBM and atomicAdds into L2-resident pf_ffn_out[B, n_embd]!
// Grid: ((n_embd + 3) / 4, 8*B + 1), Block: 128
template <int B, int EXP_TYPE, int SH_TYPE>
__global__ void k_moe_down_dedup_scatter_b4(const uint8_t* __restrict__ down_exps,
                                            const uint8_t* __restrict__ down_shexp,
                                            const Q81BlockDev* __restrict__ act_q8, // [B, 9, n_ff_exp/32]
                                            const int32_t* __restrict__ uniq_exp,
                                            const uint32_t* __restrict__ uniq_mask,
                                            const int8_t* __restrict__ uniq_slot,
                                            const float* __restrict__ uniq_w,
                                            float* __restrict__ out,                // [B, n_embd] (pre-zeroed)
                                            int n_ff_exp,
                                            int n_embd,
                                            size_t exp_bytes) {
    const int u = blockIdx.y;
    const bool is_sh = (u == 8 * B);
    const uint32_t mask = is_sh ? ((1u << B) - 1u) : uniq_mask[u];
    if (mask == 0u) return;

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    const int n_blocks = n_ff_exp / 256;
    const int q8_per_exp = n_ff_exp / 32; // 24

    // Cache only this unique expert's active tokens' act_q8 in shared memory (max 4 * 24 * 36 = 3.4 KB), reused across 8 rows!
    __shared__ uint32_t s_aq_u32[B * 24 * 9];
    const int n_u32_tok = q8_per_exp * 9;
    #pragma unroll
    for (int m = 0; m < B; ++m) {
        if (!((mask >> m) & 1u)) continue;
        const int sl = is_sh ? 8 : (int) uniq_slot[u * 8 + m];
        const uint32_t* src = reinterpret_cast<const uint32_t*>(act_q8 + ((size_t) m * 9 + sl) * q8_per_exp);
        uint32_t* dst = s_aq_u32 + m * n_u32_tok;
        for (int i = threadIdx.x; i < n_u32_tok; i += 256) dst[i] = src[i];
    }
    __syncthreads();
    if (row >= n_embd) return;
    const Q81BlockDev* saq = reinterpret_cast<const Q81BlockDev*>(s_aq_u32);
    const int qtype = is_sh ? SH_TYPE : EXP_TYPE;
    const size_t blk_bytes = (qtype == 12) ? 144 : 210;
    const uint8_t* row_ptr = is_sh
        ? (down_shexp + (size_t) row * n_blocks * blk_bytes)
        : (down_exps + (size_t) uniq_exp[u] * exp_bytes + (size_t) row * n_blocks * blk_bytes);

    int slots[B];
    float ws[B];
    float acc[B];
    #pragma unroll
    for (int m = 0; m < B; ++m) {
        slots[m] = is_sh ? 8 : (int) uniq_slot[u * 8 + m];
        ws[m] = is_sh ? 1.0f : uniq_w[u * 8 + m];
        acc[m] = 0.0f;
    }

    const int sub = lane >> 2;
    const int t   = lane & 3;
    if (qtype == 12) {
        const int j64   = sub >> 1;
        const int shift = (sub & 1) * 4;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row_ptr + (size_t) b * 144;
            const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
            int sc, mn;
            get_scale_min_k4_dev(sub, blk + 4, sc, mn);
            const float d_sc = dm.x * (float) sc, dmin_m = dm.y * (float) mn;
            const uint2 qr = __ldg(reinterpret_cast<const uint2*>(blk + 16 + 32 * j64 + 8 * t));
            const int32_t v0 = (int32_t) ((qr.x >> shift) & 0x0F0F0F0Fu);
            const int32_t v1 = (int32_t) ((qr.y >> shift) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                if (!((mask >> m) & 1u)) continue;
                const Q81BlockDev* xb = saq + m * q8_per_exp + b * 8 + sub;
                const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 8 * t);
                int sumi = __dp4a(v0, xq32[0], 0); sumi = __dp4a(v1, xq32[1], sumi);
                const float2 dsf = __half22float2(xb->ds);
                acc[m] += d_sc * dsf.x * (float) sumi;
                if (t == 0) acc[m] -= dmin_m * dsf.y;
            }
        }
    } else {
        const int n        = sub >> 2;
        const int qu       = sub & 3;
        const int ql_shift = (qu >= 2) ? 4 : 0;
        const int qh_shift = qu * 2;
        const int sc_idx   = 2 * qu + (t >> 1);
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row_ptr + (size_t) b * 210;
            const float d = h2f_u8(blk + 208);
            const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192)[8 * n + sc_idx];
            const float d_sc = d * (float) sc;
            const uint2 qlr = ldg_u2_align2(blk + 64 * n + ((qu & 1) ? 32 : 0) + 8 * t);
            const uint2 qhr = ldg_u2_align2(blk + 128 + 32 * n + 8 * t);
            const int32_t v0 = (int32_t) (((qlr.x >> ql_shift) & 0x0F0F0F0Fu) | (((qhr.x >> qh_shift) & 0x03030303u) << 4));
            const int32_t v1 = (int32_t) (((qlr.y >> ql_shift) & 0x0F0F0F0Fu) | (((qhr.y >> qh_shift) & 0x03030303u) << 4));
            #pragma unroll
            for (int m = 0; m < B; ++m) {
                if (!((mask >> m) & 1u)) continue;
                const Q81BlockDev* xb = saq + m * q8_per_exp + b * 8 + sub;
                const int32_t* xq32 = reinterpret_cast<const int32_t*>(xb->qs + 8 * t);
                const int32_t x0 = xq32[0], x1 = xq32[1];
                int sumi = __dp4a(v0, x0, 0); sumi = __dp4a(v1, x1, sumi);
                int sum32 = __dp4a(0x20202020, x0, 0); sum32 = __dp4a(0x20202020, x1, sum32);
                const float d_x = __low2float(xb->ds);
                acc[m] += d_sc * d_x * (float) (sumi - sum32);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < B; ++m) {
        if (!((mask >> m) & 1u)) continue;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], off);
        if (lane == 0) {
            atomicAdd(&out[(size_t) m * n_embd + row], acc[m] * ws[m]);
        }
    }
}

__global__ void k_zero_f32(float* __restrict__ p, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.0f;
}


// ==================== Phase 24a: 1-Launch Register-Resident B<=4 Conv1D + GDN with Inline Snapshots ====================
// Replaces 22 launches/layer (528 launches/step + 144 MB D2D memcpy!) with 4 launches/layer (ZERO D2D memcpy!)

template <int B>
__global__ void k_ssm_conv1d_silu_b4_snap_f32(float* __restrict__ conv_state,
                                              float* __restrict__ snap0,
                                              float* __restrict__ snap1,
                                              float* __restrict__ snap2,
                                              float* __restrict__ snap3,
                                              float* __restrict__ snap4,
                                              float* __restrict__ snap5,
                                              float* __restrict__ snap6,
                                              const float* __restrict__ qkv_in, // [B, conv_ch]
                                              const float* __restrict__ w_conv, // [conv_ch, 4]
                                              float* __restrict__ conv_out,     // [B, conv_ch]
                                              int conv_ch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_ch) return;

    float s0 = conv_state[0 * conv_ch + c];
    float s1 = conv_state[1 * conv_ch + c];
    float s2 = conv_state[2 * conv_ch + c];
    const float4 wc = *reinterpret_cast<const float4*>(w_conv + c * 4);

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float s3 = qkv_in[(size_t) t * conv_ch + c];
        const float acc = s0 * wc.x + s1 * wc.y + s2 * wc.z + s3 * wc.w;
        conv_out[(size_t) t * conv_ch + c] = acc / (1.0f + __expf(-acc));
        s0 = s1; s1 = s2; s2 = s3;
        if (t < B - 1) {
            float* sn = (t==0)?snap0:(t==1)?snap1:(t==2)?snap2:(t==3)?snap3:(t==4)?snap4:(t==5)?snap5:snap6;
            sn[0 * conv_ch + c] = s0;
            sn[1 * conv_ch + c] = s1;
            sn[2 * conv_ch + c] = s2;
        }
    }
    conv_state[0 * conv_ch + c] = s0;
    conv_state[1 * conv_ch + c] = s1;
    conv_state[2 * conv_ch + c] = s2;
}

template <int B>
__global__ void k_gdn_step_b4_snap_f32(float* __restrict__ state,          // [h_v, 128_col, 128_row]
                                       float* __restrict__ snap0,
                                       float* __restrict__ snap1,
                                       float* __restrict__ snap2,
                                       float* __restrict__ snap3,
                                       float* __restrict__ snap4,
                                       float* __restrict__ snap5,
                                       float* __restrict__ snap6,
                                       const float* __restrict__ conv_out, // [B, conv_ch]
                                       const float* __restrict__ exp_gate, // [B, h_v] (already expf!)
                                       const float* __restrict__ beta,     // [B, h_v]
                                       float* __restrict__ output,         // [B, h_v * 128]
                                       int conv_ch, int h_k, int h_v, float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int c0   = blockIdx.z * 16 + threadIdx.y * 4;
    const int qk_head = head / (h_v / h_k);
    const int key_dim = h_k * 128;

    const size_t st_off = ((size_t) head * 128 + c0) * 128;
    float4* st4 = reinterpret_cast<float4*>(state + st_off);
    float4 s0 = st4[0 * 32 + lane];
    float4 s1 = st4[1 * 32 + lane];
    float4 s2 = st4[2 * 32 + lane];
    float4 s3 = st4[3 * 32 + lane];

    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float* row = conv_out + (size_t) t * conv_ch;
        const float4 qv = reinterpret_cast<const float4*>(row + qk_head * 128)[lane];
        const float4 kv = reinterpret_cast<const float4*>(row + key_dim + qk_head * 128)[lane];
        const float4 vv = *reinterpret_cast<const float4*>(row + 2 * key_dim + head * 128 + c0);
        const float g_val = exp_gate[(size_t) t * h_v + head];
        const float b_val = beta[(size_t) t * h_v + head];

        float kv0 = s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w;
        float kv1 = s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w;
        float kv2 = s2.x * kv.x + s2.y * kv.y + s2.z * kv.z + s2.w * kv.w;
        float kv3 = s3.x * kv.x + s3.y * kv.y + s3.z * kv.z + s3.w * kv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kv0 += __shfl_xor_sync(0xffffffffu, kv0, off);
            kv1 += __shfl_xor_sync(0xffffffffu, kv1, off);
            kv2 += __shfl_xor_sync(0xffffffffu, kv2, off);
            kv3 += __shfl_xor_sync(0xffffffffu, kv3, off);
        }

        const float d0 = (vv.x - g_val * kv0) * b_val;
        const float d1 = (vv.y - g_val * kv1) * b_val;
        const float d2 = (vv.z - g_val * kv2) * b_val;
        const float d3 = (vv.w - g_val * kv3) * b_val;

        s0 = make_float4(g_val * s0.x + kv.x * d0, g_val * s0.y + kv.y * d0, g_val * s0.z + kv.z * d0, g_val * s0.w + kv.w * d0);
        s1 = make_float4(g_val * s1.x + kv.x * d1, g_val * s1.y + kv.y * d1, g_val * s1.z + kv.z * d1, g_val * s1.w + kv.w * d1);
        s2 = make_float4(g_val * s2.x + kv.x * d2, g_val * s2.y + kv.y * d2, g_val * s2.z + kv.z * d2, g_val * s2.w + kv.w * d2);
        s3 = make_float4(g_val * s3.x + kv.x * d3, g_val * s3.y + kv.y * d3, g_val * s3.z + kv.z * d3, g_val * s3.w + kv.w * d3);

        if (t < B - 1) {
            float4* sn4 = reinterpret_cast<float4*>(((t==0)?snap0:(t==1)?snap1:(t==2)?snap2:(t==3)?snap3:(t==4)?snap4:(t==5)?snap5:snap6) + st_off);
            sn4[0 * 32 + lane] = s0;
            sn4[1 * 32 + lane] = s1;
            sn4[2 * 32 + lane] = s2;
            sn4[3 * 32 + lane] = s3;
        }

        float a0 = s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w;
        float a1 = s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w;
        float a2 = s2.x * qv.x + s2.y * qv.y + s2.z * qv.z + s2.w * qv.w;
        float a3 = s3.x * qv.x + s3.y * qv.y + s3.z * qv.z + s3.w * qv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, off);
            a1 += __shfl_xor_sync(0xffffffffu, a1, off);
            a2 += __shfl_xor_sync(0xffffffffu, a2, off);
            a3 += __shfl_xor_sync(0xffffffffu, a3, off);
        }

        if (lane == 0) {
            *reinterpret_cast<float4*>(output + ((size_t) t * h_v + head) * 128 + c0) =
                make_float4(a0 * scale, a1 * scale, a2 * scale, a3 * scale);
        }
    }

    st4[0 * 32 + lane] = s0;
    st4[1 * 32 + lane] = s1;
    st4[2 * 32 + lane] = s2;
    st4[3 * 32 + lane] = s3;
}


// ==================== Phase 27: Inkling2-Style Online Argmax + Top-1 Softmax Confidence (pmax) ====================
// Computes exact (argmax_id, pmax = 1 / sum_j exp(x_j - max)) in 1 pass over logits (ZERO extra HBM reads!)
__global__ void k_argmax_pmax_pass1_f32(const float* __restrict__ x,
                                        int n,
                                        float* __restrict__ blk_vals,
                                        int32_t* __restrict__ blk_ids,
                                        float* __restrict__ blk_sums) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    float sum_e = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float v = x[i];
        if (v > best_v) {
            sum_e = sum_e * __expf(best_v - v) + 1.0f;
            best_v = v;
            best_i = i;
        } else {
            sum_e += __expf(v - best_v);
        }
    }
    s_val[tid] = best_v;
    s_id[tid] = best_i;
    s_sum[tid] = sum_e;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float va = s_val[tid], vb = s_val[tid + s];
            if (vb > va) {
                s_sum[tid] = s_sum[tid] * __expf(va - vb) + s_sum[tid + s];
                s_val[tid] = vb;
                s_id[tid] = s_id[tid + s];
            } else {
                s_sum[tid] = s_sum[tid] + s_sum[tid + s] * __expf(vb - va);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_vals[blockIdx.x] = s_val[0];
        blk_ids[blockIdx.x] = s_id[0];
        blk_sums[blockIdx.x] = s_sum[0];
    }
}

__global__ void k_argmax_pmax_pass2_f32(const float* __restrict__ blk_vals,
                                        const int32_t* __restrict__ blk_ids,
                                        const float* __restrict__ blk_sums,
                                        int n_blks,
                                        int32_t* __restrict__ out_id,
                                        float* __restrict__ out_pmax) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    s_val[tid] = (tid < n_blks) ? blk_vals[tid] : -1e30f;
    s_id[tid] = (tid < n_blks) ? blk_ids[tid] : 0;
    s_sum[tid] = (tid < n_blks) ? blk_sums[tid] : 0.0f;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float va = s_val[tid], vb = s_val[tid + s];
            if (vb > va) {
                s_sum[tid] = s_sum[tid] * __expf(va - vb) + s_sum[tid + s];
                s_val[tid] = vb;
                s_id[tid] = s_id[tid + s];
            } else {
                s_sum[tid] = s_sum[tid] + s_sum[tid + s] * __expf(vb - va);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_id[0] = s_id[0];
        out_pmax[0] = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
    }
}


// ==================== Phase 29: Q8_0 MLA KV Cache Kernels (576 = 18 x 32-elem blocks, 612 B/tok) ====================
// Keeps Indexer (idx_caches) in lossless FP16 so Top-2048 selection is 100% identical to FP16!

// 1. Store 1 token (c_KV[512] + k_PE[64]) into Q8_0 KV cache (Grid: 18, Block: 32)
__global__ void k_store_kv_q8(const float* __restrict__ kv_cmpr,
                              const float* __restrict__ k_pe,
                              int8_t* __restrict__ kv_q,
                              __half* __restrict__ kv_s,
                              int pos_imm,
                              const int32_t* __restrict__ d_pos,
                              int n_lora_kv,
                              int n_rot) {
    const int b = blockIdx.x;    // 0..17
    const int lane = threadIdx.x; // 0..31
    const int idx = b * 32 + lane;
    const float v = (idx < n_lora_kv) ? kv_cmpr[idx] : k_pe[idx - n_lora_kv];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int pos = d_pos ? (*d_pos) : pos_imm;
    const int dk = n_lora_kv + n_rot;
    kv_q[(size_t) pos * dk + idx] = (int8_t) __float2int_rn(v * inv_d);
    if (lane == 0) kv_s[(size_t) pos * (dk / 32) + b] = __float2half_rn(d);
}

// 2. Store T tokens into Q8_0 KV cache (Grid: (18, T), Block: 32)
__global__ void k_store_kv_batch_q8(const float* __restrict__ kv_cmpr,
                                    const float* __restrict__ k_pe,
                                    int8_t* __restrict__ kv_q,
                                    __half* __restrict__ kv_s,
                                    int pos0_imm,
                                    const int32_t* __restrict__ d_pos0,
                                    int n_lora_kv,
                                    int n_rot) {
    const int b = blockIdx.x;     // 0..17
    const int t = blockIdx.y;     // 0..T-1
    const int lane = threadIdx.x; // 0..31
    const int idx = b * 32 + lane;
    const float v = (idx < n_lora_kv)
                  ? kv_cmpr[(size_t) t * n_lora_kv + idx]
                  : k_pe[(size_t) t * n_rot + (idx - n_lora_kv)];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int pos = (d_pos0 ? (*d_pos0) : pos0_imm) + t;
    const int dk = n_lora_kv + n_rot;
    kv_q[(size_t) pos * dk + idx] = (int8_t) __float2int_rn(v * inv_d);
    if (lane == 0) kv_s[(size_t) pos * (dk / 32) + b] = __float2half_rn(d);
}

// 3. Dequantize [0..n_tok) of Q8_0 KV cache to FP16 for Dense Prefill (seq <= 2048): Grid (18, n_tok), Block 32
__global__ void k_dequant_kv_q8_to_f16(const int8_t* __restrict__ kv_q,
                                       const __half* __restrict__ kv_s,
                                       __half* __restrict__ dst_f16,
                                       int dk) {
    const int b = blockIdx.x;
    const int pos = blockIdx.y;
    const int lane = threadIdx.x;
    const float sc = __half2float(__ldg(kv_s + (size_t) pos * (dk / 32) + b));
    const int8_t q = __ldg(kv_q + (size_t) pos * dk + b * 32 + lane);
    dst_f16[(size_t) pos * dk + b * 32 + lane] = __float2half_rn((float) q * sc);
}

// 4. Fused Flash-MLA-Sparse WMMA reading Q8_0 KV cache directly (87,040 B dynamic smem, Grid: sub_T, Block: 256)
__global__ void __launch_bounds__(256, 1)
k_flash_mla_sparse_wmma_q8(const float* __restrict__ Qcur,      // [sub_T, 32, 576]
                           const int8_t* __restrict__ kv_q,     // [max_ctx, 576]
                           const __half* __restrict__ kv_s,     // [max_ctx, 18]
                           const int32_t* __restrict__ sel_idx, // [sub_T, top_k]
                           float* __restrict__ out_ctx,         // [sub_T, 32, 512]
                           int top_k,
                           float kq_scale,
                           float skip_thresh = 0.0f) {
    using namespace nvcuda;
    extern __shared__ char smem_raw[];
    __half* sh_q     = reinterpret_cast<__half*>(smem_raw);
    __half* sh_kv    = sh_q + 32 * 584;
    float*  sh_s0    = reinterpret_cast<float*>(sh_kv + 32 * 584);
    float*  sh_s1    = sh_s0 + 32 * 36;
    __half* sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);
    float*  sh_m     = reinterpret_cast<float*>(sh_p + 32 * 40);
    float*  sh_l     = sh_m + 32;
    float*  sh_alpha = sh_l + 32;
    int32_t* sh_idx  = reinterpret_cast<int32_t*>(sh_alpha + 32);

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* q_src = Qcur + (size_t) t * 32 * 576;
    #pragma unroll
    for (int r = warp_id; r < 32; r += 8) {
        const float4* qs4 = reinterpret_cast<const float4*>(q_src + r * 576);
        __half2* qd2 = reinterpret_cast<__half2*>(sh_q + r * 584);
        #pragma unroll
        for (int c = lane; c < 144; c += 32) {
            const float4 v = qs4[c];
            qd2[2 * c]     = __halves2half2(__float2half(v.x), __float2half(v.y));
            qd2[2 * c + 1] = __halves2half2(__float2half(v.z), __float2half(v.w));
        }
    }
    if (tid < 32) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    const int m_tile = warp_id >> 2;
    const int v_grp  = warp_id & 3;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) wmma::fill_fragment(o_frag[vt], 0.0f);

    const int r0 = m_tile * 16 + (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;

    const int sm_tile = (warp_id >> 1) & 1;
    const int sn_tile = warp_id & 1;
    const int sk_half = warp_id >> 2;

    const int32_t* sel_t = sel_idx + (size_t) t * top_k;
    const int blk4 = lane >> 3;
    const int sub8 = lane & 7;
    const int blk2 = lane >> 4;
    const int sub16 = lane & 15;

    // Phase 52a: Prologue load & dequant tile k0 = 0 directly (no sh_idx sync!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = warp_id + i * 8;
        const int pos = __ldg(sel_t + r);
        const int8_t* q_row = kv_q + (size_t) pos * 576;
        const __half* s_row = kv_s + (size_t) pos * 18;
        __half* dst = sh_kv + r * 584;
        #pragma unroll
        for (int b = 0; b < 16; b += 4) {
            const int bb = b + blk4;
            const float sc = __half2float(__ldg(s_row + bb));
            const char4 v = __ldg(reinterpret_cast<const char4*>(q_row + bb * 32) + sub8);
            __half2 h0 = __halves2half2(__float2half_rn((float) v.x * sc), __float2half_rn((float) v.y * sc));
            __half2 h1 = __halves2half2(__float2half_rn((float) v.z * sc), __float2half_rn((float) v.w * sc));
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            reinterpret_cast<uint2*>(dst + bb * 32)[sub8] = u;
        }
        {
            const int bb = 16 + blk2;
            const float sc = __half2float(__ldg(s_row + bb));
            const char2 v = __ldg(reinterpret_cast<const char2*>(q_row + bb * 32) + sub16);
            reinterpret_cast<__half2*>(dst + bb * 32)[sub16] =
                __halves2half2(__float2half_rn((float) v.x * sc), __float2half_rn((float) v.y * sc));
        }
    }
    __syncthreads();

    for (int k0 = 0; k0 < top_k; k0 += 32) {
        // Phase 52a: Prefetch NEXT Q8_0 tile (k0 + 32) into registers BEFORE Score/Context WMMA!
        const int knext = k0 + 32;
        const bool has_next = (knext < top_k);
        char4 pq[4][4];
        __half ps[4][4];
        char2 pq2[4];
        __half ps2[4];
        if (has_next) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = warp_id + i * 8;
                const int pos = __ldg(sel_t + knext + r);
                const int8_t* q_row = kv_q + (size_t) pos * 576;
                const __half* s_row = kv_s + (size_t) pos * 18;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int bb = bi * 4 + blk4;
                    ps[i][bi] = __ldg(s_row + bb);
                    pq[i][bi] = __ldg(reinterpret_cast<const char4*>(q_row + bb * 32) + sub8);
                }
                const int bb2 = 16 + blk2;
                ps2[i] = __ldg(s_row + bb2);
                pq2[i] = __ldg(reinterpret_cast<const char2*>(q_row + bb2 * 32) + sub16);
            }
        }

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        const int k_start = sk_half * 288;
        const int k_end   = k_start + 288;
        #pragma unroll 4
        for (int kk = k_start; kk < k_end; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
            wmma::load_matrix_sync(qa, sh_q + (sm_tile * 16) * 584 + kk, 584);
            wmma::load_matrix_sync(kb, sh_kv + (sn_tile * 16) * 584 + kk, 584);
            wmma::mma_sync(s_frag, qa, kb, s_frag);
        }
        float* s_dst = (sk_half == 0) ? sh_s0 : sh_s1;
        wmma::store_matrix_sync(s_dst + (sm_tile * 16) * 36 + sn_tile * 16, s_frag, 36, wmma::mem_row_major);
        if (tid == 0 && skip_thresh > 0.0f) sh_idx[0] = 0;
        __syncthreads();

        {
            const int h = tid >> 3;
            const int sub = tid & 7;
            const int c = sub * 4;
            const float v0 = (sh_s0[h * 36 + c + 0] + sh_s1[h * 36 + c + 0]) * kq_scale;
            const float v1 = (sh_s0[h * 36 + c + 1] + sh_s1[h * 36 + c + 1]) * kq_scale;
            const float v2 = (sh_s0[h * 36 + c + 2] + sh_s1[h * 36 + c + 2]) * kq_scale;
            const float v3 = (sh_s0[h * 36 + c + 3] + sh_s1[h * 36 + c + 3]) * kq_scale;
            float rmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = __expf(m_old - m_new);
            const float p0 = __expf(v0 - m_new);
            const float p1 = __expf(v1 - m_new);
            const float p2 = __expf(v2 - m_new);
            const float p3 = __expf(v3 - m_new);

            *reinterpret_cast<__half2*>(sh_p + h * 40 + c)     = __halves2half2(__float2half(p0), __float2half(p1));
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c + 2) = __halves2half2(__float2half(p2), __float2half(p3));

            float rl = p0 + p1 + p2 + p3;
            rl += __shfl_xor_sync(0xffffffffu, rl, 4);
            rl += __shfl_xor_sync(0xffffffffu, rl, 2);
            rl += __shfl_xor_sync(0xffffffffu, rl, 1);

            if (sub == 0) {
                sh_m[h] = m_new;
                sh_l[h] = sh_l[h] * alpha + rl;
                sh_alpha[h] = alpha;
                if (skip_thresh > 0.0f && (rmax - m_old) >= -skip_thresh) {
                    // Mark block active (reuse sh_idx[0] as block-active flag after kv gather!)
                    sh_idx[0] = 1;
                }
            }
        }
        __syncthreads();

        // Phase 38c (Opt-In BLASST Skip Softmax): if ALL 32 heads fall below -skip_thresh, skip P @ V WMMA!
        if (!(skip_thresh > 0.0f && sh_idx[0] == 0)) {
            const float a0 = sh_alpha[r0];
            const float a1 = sh_alpha[r1];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) {
                o_frag[vt].x[0] *= a0; o_frag[vt].x[1] *= a0; o_frag[vt].x[4] *= a0; o_frag[vt].x[5] *= a0;
                o_frag[vt].x[2] *= a1; o_frag[vt].x[3] *= a1; o_frag[vt].x[6] *= a1; o_frag[vt].x[7] *= a1;
            }
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, sh_p + (m_tile * 16) * 40 + kk, 40);
                #pragma unroll
                for (int vt = 0; vt < 8; ++vt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, sh_kv + kk * 584 + (v_grp * 8 + vt) * 16, 584);
                    wmma::mma_sync(o_frag[vt], pa, vb, o_frag[vt]);
                }
            }
        }
        if (has_next) {
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = warp_id + i * 8;
                __half* dst = sh_kv + r * 584;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int bb = bi * 4 + blk4;
                    const float sc = __half2float(ps[i][bi]);
                    const char4 v = pq[i][bi];
                    __half2 h0 = __halves2half2(__float2half_rn((float) v.x * sc), __float2half_rn((float) v.y * sc));
                    __half2 h1 = __halves2half2(__float2half_rn((float) v.z * sc), __float2half_rn((float) v.w * sc));
                    uint2 u;
                    u.x = *reinterpret_cast<const uint32_t*>(&h0);
                    u.y = *reinterpret_cast<const uint32_t*>(&h1);
                    reinterpret_cast<uint2*>(dst + bb * 32)[sub8] = u;
                }
                {
                    const int bb2 = 16 + blk2;
                    const float sc = __half2float(ps2[i]);
                    const char2 v = pq2[i];
                    reinterpret_cast<__half2*>(dst + bb2 * 32)[sub16] =
                        __halves2half2(__float2half_rn((float) v.x * sc), __float2half_rn((float) v.y * sc));
                }
            }
            __syncthreads();
        }
    }

    const float inv0 = 1.0f / sh_l[r0];
    const float inv1 = 1.0f / sh_l[r1];
    float* out_t = out_ctx + (size_t) t * 32 * 512 + (m_tile * 16) * 512;
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) {
        o_frag[vt].x[0] *= inv0; o_frag[vt].x[1] *= inv0; o_frag[vt].x[4] *= inv0; o_frag[vt].x[5] *= inv0;
        o_frag[vt].x[2] *= inv1; o_frag[vt].x[3] *= inv1; o_frag[vt].x[6] *= inv1; o_frag[vt].x[7] *= inv1;
        wmma::store_matrix_sync(out_t + (v_grp * 8 + vt) * 16, o_frag[vt], 512, wmma::mem_row_major);
    }
}

// 5. Phase 33a: Decode B=1 Split-K 8-Head Warp-Per-Head MLA reading Q8_0 KV cache (Grid: (4, split_k), Block: 256)
// 128-bit int4 coalesced loads, 4-token SMEM staging (0.5 barriers/tok), pure warp-shuffle dot reduction!
__global__ void __launch_bounds__(256, 2)
k_mla_sparse_attn_splitk_4h_q8(const float* __restrict__ Qcur,
                               const int8_t* __restrict__ kv_q,
                               const __half* __restrict__ kv_s,
                               const int32_t* __restrict__ sel_idx,
                               float* __restrict__ part_out,
                               float* __restrict__ part_m,
                               float* __restrict__ part_l,
                               int n_sel_fixed,
                               const int32_t* __restrict__ d_pos,
                               int split_k,
                               float kq_scale) {
    const int hg   = blockIdx.x;        // 0..3 (8 heads per CTA)
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;          // 0..7 -> head within group
    const int lane = tid & 31;          // 0..31 -> 16 dims of kv_cmpr + 2 dims of k_pe
    const int h    = hg * 8 + warp;

    const int n_sel = (sel_idx != nullptr) ? n_sel_fixed : (d_pos ? ((*d_pos) + 1) : n_sel_fixed);
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    const float* qt = Qcur + (size_t) h * 576;
    const float4* q4 = reinterpret_cast<const float4*>(qt + 16 * lane);
    float4 qv0 = q4[0], qv1 = q4[1], qv2 = q4[2], qv3 = q4[3];
    const float qr0 = qt[512 + 2 * lane];
    const float qr1 = qt[512 + 2 * lane + 1];

    float acc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    __shared__ int4  s_kv4[2][4][32];
    __shared__ char2 s_kr2[2][4][32];
    __shared__ float s_sc[2][4][18];

    const int tk  = tid >> 6; // 0..3
    const int sub = tid & 63; // 0..63
    const int blk_kv = lane >> 1;
    const int blk_pe = 16 + (lane >> 4);

    auto load_tile = [&](int buf, int s_base) {
        if (s_base + tk < s1) {
            const int pos = sel_idx ? __ldg(sel_idx + s_base + tk) : (s_base + tk);
            const int8_t* q_row = kv_q + (size_t) pos * 576;
            if (sub < 32) {
                s_kv4[buf][tk][sub] = __ldg(reinterpret_cast<const int4*>(q_row) + sub);
            } else {
                s_kr2[buf][tk][sub - 32] = __ldg(reinterpret_cast<const char2*>(q_row + 512) + (sub - 32));
            }
            if (sub < 18) {
                s_sc[buf][tk][sub] = __half2float(__ldg(kv_s + (size_t) pos * 18 + sub));
            }
        }
    };

    int cur = 0;
    if (s0 < s1) load_tile(0, s0);
    __syncthreads();

    for (int s = s0; s < s1; s += 4) {
        const int nxt = cur ^ 1;
        if (s + 4 < s1) load_tile(nxt, s + 4);

        const int nb = min(4, s1 - s);
        #pragma unroll
        for (int bi = 0; bi < nb; ++bi) {
            const int4 v4 = s_kv4[cur][bi][lane];
            const float b0  = (float) ((v4.x << 24) >> 24), b1  = (float) ((v4.x << 16) >> 24);
            const float b2  = (float) ((v4.x << 8)  >> 24), b3  = (float) (v4.x >> 24);
            const float b4  = (float) ((v4.y << 24) >> 24), b5  = (float) ((v4.y << 16) >> 24);
            const float b6  = (float) ((v4.y << 8)  >> 24), b7  = (float) (v4.y >> 24);
            const float b8  = (float) ((v4.z << 24) >> 24), b9  = (float) ((v4.z << 16) >> 24);
            const float b10 = (float) ((v4.z << 8)  >> 24), b11 = (float) (v4.z >> 24);
            const float b12 = (float) ((v4.w << 24) >> 24), b13 = (float) ((v4.w << 16) >> 24);
            const float b14 = (float) ((v4.w << 8)  >> 24), b15 = (float) (v4.w >> 24);
            const float sc = s_sc[cur][bi][blk_kv];
            const char2 kr2 = s_kr2[cur][bi][lane];
            const float sc_pe = s_sc[cur][bi][blk_pe];

            float dot_kv =
                qv0.x * b0  + qv0.y * b1  + qv0.z * b2  + qv0.w * b3  +
                qv1.x * b4  + qv1.y * b5  + qv1.z * b6  + qv1.w * b7  +
                qv2.x * b8  + qv2.y * b9  + qv2.z * b10 + qv2.w * b11 +
                qv3.x * b12 + qv3.y * b13 + qv3.z * b14 + qv3.w * b15;
            float dot = dot_kv * sc + (qr0 * (float) kr2.x + qr1 * (float) kr2.y) * sc_pe;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            const float logit = __shfl_sync(0xffffffffu, dot, 0) * kq_scale;

            const float next_max = fmaxf(m_max, logit);
            const float alpha = __expf(m_max - next_max);
            const float p = __expf(logit - next_max);
            l_sum = l_sum * alpha + p;
            m_max = next_max;
            const float p_sc = p * sc;
            acc[0]  = acc[0]  * alpha + p_sc * b0;  acc[1]  = acc[1]  * alpha + p_sc * b1;
            acc[2]  = acc[2]  * alpha + p_sc * b2;  acc[3]  = acc[3]  * alpha + p_sc * b3;
            acc[4]  = acc[4]  * alpha + p_sc * b4;  acc[5]  = acc[5]  * alpha + p_sc * b5;
            acc[6]  = acc[6]  * alpha + p_sc * b6;  acc[7]  = acc[7]  * alpha + p_sc * b7;
            acc[8]  = acc[8]  * alpha + p_sc * b8;  acc[9]  = acc[9]  * alpha + p_sc * b9;
            acc[10] = acc[10] * alpha + p_sc * b10; acc[11] = acc[11] * alpha + p_sc * b11;
            acc[12] = acc[12] * alpha + p_sc * b12; acc[13] = acc[13] * alpha + p_sc * b13;
            acc[14] = acc[14] * alpha + p_sc * b14; acc[15] = acc[15] * alpha + p_sc * b15;
        }
        cur = nxt;
        __syncthreads();
    }

    const size_t base = (size_t) h * split_k + sp;
    float4* po4 = reinterpret_cast<float4*>(part_out + base * 512 + 16 * lane);
    po4[0] = make_float4(acc[0],  acc[1],  acc[2],  acc[3]);
    po4[1] = make_float4(acc[4],  acc[5],  acc[6],  acc[7]);
    po4[2] = make_float4(acc[8],  acc[9],  acc[10], acc[11]);
    po4[3] = make_float4(acc[12], acc[13], acc[14], acc[15]);
    if (lane == 0) {
        part_m[base] = m_max;
        part_l[base] = l_sum;
    }
}

// 6. Phase 33a: Verify B<=8 Split-K 8-Head Warp-Per-Head Batched MLA reading Q8_0 KV cache (Grid: (4, split_k, B), Block: 256)
__global__ void __launch_bounds__(256, 2)
k_mla_sparse_attn_splitk_4h_batch_dpos_q8(const float* __restrict__ Qcur,
                                          const int8_t* __restrict__ kv_q,
                                          const __half* __restrict__ kv_s,
                                          const int32_t* __restrict__ sel_all,
                                          float* __restrict__ part_out,
                                          float* __restrict__ part_m,
                                          float* __restrict__ part_l,
                                          const int32_t* __restrict__ d_pos0,
                                          int top_k, int split_k, float kq_scale) {
    const int hg   = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = hg * 8 + warp;

    const int n_sel = (sel_all != nullptr) ? top_k : ((*d_pos0) + t + 1);
    const int32_t* sel_idx = (sel_all != nullptr) ? (sel_all + (size_t) t * top_k) : nullptr;
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0 = sp * chunk;
    const int s1 = min(n_sel, s0 + chunk);

    const float* qt = Qcur + ((size_t) t * 32 + h) * 576;
    const float4* q4 = reinterpret_cast<const float4*>(qt + 16 * lane);
    float4 qv0 = q4[0], qv1 = q4[1], qv2 = q4[2], qv3 = q4[3];
    const float qr0 = qt[512 + 2 * lane];
    const float qr1 = qt[512 + 2 * lane + 1];

    float acc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
    float m_max = -1e30f, l_sum = 0.0f;

    __shared__ int4  s_kv4[4][32];
    __shared__ char2 s_kr2[4][32];
    __shared__ float s_sc[4][18];

    const int tk  = tid >> 6;
    const int sub = tid & 63;
    const int blk_kv = lane >> 1;
    const int blk_pe = 16 + (lane >> 4);

    for (int s = s0; s < s1; s += 4) {
        if (s + tk < s1) {
            const int pos = sel_idx ? sel_idx[s + tk] : (s + tk);
            const int8_t* q_row = kv_q + (size_t) pos * 576;
            if (sub < 32) {
                s_kv4[tk][sub] = __ldg(reinterpret_cast<const int4*>(q_row) + sub);
            } else {
                s_kr2[tk][sub - 32] = __ldg(reinterpret_cast<const char2*>(q_row + 512) + (sub - 32));
            }
            if (sub < 18) {
                s_sc[tk][sub] = __half2float(__ldg(kv_s + (size_t) pos * 18 + sub));
            }
        }
        __syncthreads();

        const int nb = min(4, s1 - s);
        #pragma unroll
        for (int bi = 0; bi < nb; ++bi) {
            const int4 v4 = s_kv4[bi][lane];
            const float b0  = (float) ((v4.x << 24) >> 24), b1  = (float) ((v4.x << 16) >> 24);
            const float b2  = (float) ((v4.x << 8)  >> 24), b3  = (float) (v4.x >> 24);
            const float b4  = (float) ((v4.y << 24) >> 24), b5  = (float) ((v4.y << 16) >> 24);
            const float b6  = (float) ((v4.y << 8)  >> 24), b7  = (float) (v4.y >> 24);
            const float b8  = (float) ((v4.z << 24) >> 24), b9  = (float) ((v4.z << 16) >> 24);
            const float b10 = (float) ((v4.z << 8)  >> 24), b11 = (float) (v4.z >> 24);
            const float b12 = (float) ((v4.w << 24) >> 24), b13 = (float) ((v4.w << 16) >> 24);
            const float b14 = (float) ((v4.w << 8)  >> 24), b15 = (float) (v4.w >> 24);
            const float sc = s_sc[bi][blk_kv];
            const char2 kr2 = s_kr2[bi][lane];
            const float sc_pe = s_sc[bi][blk_pe];

            float dot_kv =
                qv0.x * b0  + qv0.y * b1  + qv0.z * b2  + qv0.w * b3  +
                qv1.x * b4  + qv1.y * b5  + qv1.z * b6  + qv1.w * b7  +
                qv2.x * b8  + qv2.y * b9  + qv2.z * b10 + qv2.w * b11 +
                qv3.x * b12 + qv3.y * b13 + qv3.z * b14 + qv3.w * b15;
            float dot = dot_kv * sc + (qr0 * (float) kr2.x + qr1 * (float) kr2.y) * sc_pe;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            const float logit = __shfl_sync(0xffffffffu, dot, 0) * kq_scale;

            const float next_max = fmaxf(m_max, logit);
            const float alpha = __expf(m_max - next_max);
            const float p = __expf(logit - next_max);
            l_sum = l_sum * alpha + p;
            m_max = next_max;
            const float p_sc = p * sc;
            acc[0]  = acc[0]  * alpha + p_sc * b0;  acc[1]  = acc[1]  * alpha + p_sc * b1;
            acc[2]  = acc[2]  * alpha + p_sc * b2;  acc[3]  = acc[3]  * alpha + p_sc * b3;
            acc[4]  = acc[4]  * alpha + p_sc * b4;  acc[5]  = acc[5]  * alpha + p_sc * b5;
            acc[6]  = acc[6]  * alpha + p_sc * b6;  acc[7]  = acc[7]  * alpha + p_sc * b7;
            acc[8]  = acc[8]  * alpha + p_sc * b8;  acc[9]  = acc[9]  * alpha + p_sc * b9;
            acc[10] = acc[10] * alpha + p_sc * b10; acc[11] = acc[11] * alpha + p_sc * b11;
            acc[12] = acc[12] * alpha + p_sc * b12; acc[13] = acc[13] * alpha + p_sc * b13;
            acc[14] = acc[14] * alpha + p_sc * b14; acc[15] = acc[15] * alpha + p_sc * b15;
        }
        __syncthreads();
    }

    const size_t base = ((size_t) t * 32 + h) * split_k + sp;
    float4* po4 = reinterpret_cast<float4*>(part_out + base * 512 + 16 * lane);
    po4[0] = make_float4(acc[0],  acc[1],  acc[2],  acc[3]);
    po4[1] = make_float4(acc[4],  acc[5],  acc[6],  acc[7]);
    po4[2] = make_float4(acc[8],  acc[9],  acc[10], acc[11]);
    po4[3] = make_float4(acc[12], acc[13], acc[14], acc[15]);
    if (lane == 0) {
        part_m[base] = m_max;
        part_l[base] = l_sum;
    }
}


// ==================== Phase 31: Volta Native HMMA.884 Fused Grouped MoE Prefill ====================
// Ported from Inkling2 Round 7/9 (wmma_grouped_128_kernel) for GigaChat4 Q4_K / Q6_K MoE:
// Eliminates 30-layer D2H sync, 34,560 cuBLAS/dequant launches/chunk, and ~70 GB/chunk FP16 weight traffic!


// Dequantize 16 elements of Q4_K at [k0 + sb*16 .. +15] (16B aligned) -> __half dst[16]
__device__ __forceinline__ void dq_q4k_sub16_store(const uint8_t* __restrict__ row, int k0, int sb, __half* __restrict__ dst) {
    const int b = k0 >> 8;
    const int k_in = (k0 & 255) + sb * 16;
    const int sub = k_in >> 5;
    const int j64 = sub >> 1;
    const int shift = (sub & 1) * 4;
    const int off16 = k_in & 16;

    const uint8_t* blk = row + (size_t) b * 144;
    const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
    int sc, mn;
    get_scale_min_k4_dev(sub, blk + 4, sc, mn);
    const float ds = dm.x * (float) sc;
    const float dm_val = dm.y * (float) mn;

    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * j64 + off16));
    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
    __half2* dst2 = reinterpret_cast<__half2*>(dst);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t u = words[w] >> shift;
        const float f0 = ds * (float) (u & 0xFu) - dm_val;
        const float f1 = ds * (float) ((u >> 8) & 0xFu) - dm_val;
        const float f2 = ds * (float) ((u >> 16) & 0xFu) - dm_val;
        const float f3 = ds * (float) ((u >> 24) & 0xFu) - dm_val;
        dst2[2 * w]     = __halves2half2(__float2half_rn(f0), __float2half_rn(f1));
        dst2[2 * w + 1] = __halves2half2(__float2half_rn(f2), __float2half_rn(f3));
    }
}

// Dequantize 16 elements of Q6_K at [k0 + sb*16 .. +15] -> __half dst[16]
// Phase 35a: 16-bit __ldg (2x fewer LDG vs byte memcpy) + SM70 Software Pipelining for Q6_K HMMA MoE!
struct Q6KSub16Prefetch {
    float ds;
    uint32_t qlw[4];
    uint32_t qhw[4];
    int ql_shift, qh_shift;
};

__device__ __forceinline__ Q6KSub16Prefetch prefetch_q6k_sub16(const uint8_t* __restrict__ row, int k0, int sb) {
    Q6KSub16Prefetch p;
    const int b = k0 >> 8;
    const int k_in = (k0 & 255) + sb * 16;
    const int sub = k_in >> 5;
    const int n = sub >> 2;
    const int qu = sub & 3;
    const int off16 = k_in & 16;
    p.ql_shift = (qu >= 2) ? 4 : 0;
    p.qh_shift = qu * 2;
    const int sc_idx = 2 * qu + (off16 >> 4);

    const uint8_t* blk = row + (size_t) b * 210;
    const float d = __half2float(__ldg(reinterpret_cast<const __half*>(blk + 208)));
    const int8_t sc = __ldg(reinterpret_cast<const int8_t*>(blk + 192) + 8 * n + sc_idx);
    p.ds = d * (float) sc;

    const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(blk + 64 * n + ((qu & 1) ? 32 : 0) + off16);
    const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(blk + 128 + 32 * n + off16);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t lo_l = __ldg(ql16 + 2 * w);
        const uint32_t hi_l = __ldg(ql16 + 2 * w + 1);
        p.qlw[w] = lo_l | (hi_l << 16);
        const uint32_t lo_h = __ldg(qh16 + 2 * w);
        const uint32_t hi_h = __ldg(qh16 + 2 * w + 1);
        p.qhw[w] = lo_h | (hi_h << 16);
    }
    return p;
}

__device__ __forceinline__ void store_q6k_sub16(const Q6KSub16Prefetch& p, __half* __restrict__ dst) {
    __half2* dst2 = reinterpret_cast<__half2*>(dst);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t ql = p.qlw[w] >> p.ql_shift;
        const uint32_t qh = p.qhw[w] >> p.qh_shift;
        const int v0 = (int) ((ql & 0xFu) | ((qh & 3u) << 4)) - 32;
        const int v1 = (int) (((ql >> 8) & 0xFu) | (((qh >> 8) & 3u) << 4)) - 32;
        const int v2 = (int) (((ql >> 16) & 0xFu) | (((qh >> 16) & 3u) << 4)) - 32;
        const int v3 = (int) (((ql >> 24) & 0xFu) | (((qh >> 24) & 3u) << 4)) - 32;
        dst2[2 * w]     = __halves2half2(__float2half_rn(p.ds * (float) v0), __float2half_rn(p.ds * (float) v1));
        dst2[2 * w + 1] = __halves2half2(__float2half_rn(p.ds * (float) v2), __float2half_rn(p.ds * (float) v3));
    }
}

__device__ __forceinline__ void dq_q6k_sub16_store(const uint8_t* __restrict__ row, int k0, int sb, __half* __restrict__ dst) {
    store_q6k_sub16(prefetch_q6k_sub16(row, k0, sb), dst);
}

// Build BM=128 tile list on GPU (0 D2H sync! Halves weight reads vs BM=64!)
__global__ void k_moe_build_tiles_bm64(const int32_t* __restrict__ exp_off,
                                       int n_expert,
                                       int32_t* __restrict__ tile_exp,
                                       int32_t* __restrict__ tile_m0,
                                       int32_t* __restrict__ tile_m1,
                                       int32_t* __restrict__ d_n_tiles) {
    if (threadIdx.x != 0) return;
    int nt = 0;
    for (int e = 0; e < n_expert; ++e) {
        const int s0 = exp_off[e];
        const int s1 = exp_off[e + 1];
        for (int m0 = s0; m0 < s1; m0 += 128) {
            tile_exp[nt] = e;
            tile_m0[nt]  = m0;
            tile_m1[nt]  = min(m0 + 128, s1);
            nt++;
        }
    }
    d_n_tiles[0] = nt;
}

// Phase 32a: Indexed MoE Prefill (1Cat PR #390) + SM70 Software-Pipelined Register Prefetch (FlashAttn-V100)
// Reads x_f16[exp_tok[m0 + r], n_embd] directly (eliminating 160 MiB gather & 4.8 GB/chunk HBM traffic!)
// Overlaps next K-tile LDG (x + Q4_K weights) in registers with current tile HMMA.884!

struct Q4KSub16Prefetch {
    float ds;
    float dm_val;
    uint4 qv;
    int shift;
};

__device__ __forceinline__ Q4KSub16Prefetch prefetch_q4k_sub16(const uint8_t* __restrict__ row, int k0, int sb) {
    const int b = k0 >> 8;
    const int k_in = (k0 & 255) + sb * 16;
    const int sub = k_in >> 5;
    const int j64 = sub >> 1;
    const int shift = (sub & 1) * 4;
    const int off16 = k_in & 16;
    const uint8_t* blk = row + (size_t) b * 144;
    const float2 dm = __half22float2(__ldg(reinterpret_cast<const __half2*>(blk)));
    int sc, mn;
    get_scale_min_k4_dev(sub, blk + 4, sc, mn);
    Q4KSub16Prefetch p;
    p.ds = dm.x * (float) sc;
    p.dm_val = dm.y * (float) mn;
    p.qv = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * j64 + off16));
    p.shift = shift;
    return p;
}

__device__ __forceinline__ void store_q4k_sub16(const Q4KSub16Prefetch& p, __half* __restrict__ dst) {
    const uint32_t words[4] = {p.qv.x, p.qv.y, p.qv.z, p.qv.w};
    __half2* dst2 = reinterpret_cast<__half2*>(dst);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t u = words[w] >> p.shift;
        const float f0 = p.ds * (float) (u & 0xFu) - p.dm_val;
        const float f1 = p.ds * (float) ((u >> 8) & 0xFu) - p.dm_val;
        const float f2 = p.ds * (float) ((u >> 16) & 0xFu) - p.dm_val;
        const float f3 = p.ds * (float) ((u >> 24) & 0xFu) - p.dm_val;
        dst2[2 * w]     = __halves2half2(__float2half_rn(f0), __float2half_rn(f1));
        dst2[2 * w + 1] = __halves2half2(__float2half_rn(f2), __float2half_rn(f3));
    }
}

// Fused Indexed Gate + Up + SwiGLU + Clamp -> FP16 h16[tot_slots, n_ff] (BM=128, BN=64, SM70 Software Pipelined)
__global__ void __launch_bounds__(256, 2)
k_moe_prefill_gu_swiglu_hmma_q4k(const uint8_t* __restrict__ gate_exps,
                                 const uint8_t* __restrict__ up_exps,
                                 const __half* __restrict__ x_norm_f16,  // [T, n_embd] (NO gather needed!)
                                 const int32_t* __restrict__ exp_tok,    // [tot_slots]
                                 const int32_t* __restrict__ tile_exp,
                                 const int32_t* __restrict__ tile_m0,
                                 const int32_t* __restrict__ tile_m1,
                                 const int32_t* __restrict__ d_n_tiles,
                                 __half* __restrict__ out_h16,           // [tot_slots, n_ff]
                                 int n_embd, int n_ff,
                                 size_t gate_exp_bytes, size_t up_exp_bytes,
                                 float clamp_lim) {
    const int tid_m = blockIdx.y;
    if (tid_m >= d_n_tiles[0]) return;
    const int e = tile_exp[tid_m];
    const int m0 = tile_m0[tid_m];
    const int m1 = tile_m1[tid_m];
    const int rows = m1 - m0;
    const int n0 = blockIdx.x * 64;

    constexpr int LD = 72;
    __shared__ __align__(16) __half sx[128 * LD];
    __shared__ __align__(16) __half sw_g[64 * LD];
    __shared__ __align__(16) __half sw_u[64 * LD];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const int qa_row = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 3);
    const int kb_row = ((lane & 16) >> 2) + (lane & 8) + (lane & 3);
    const int acc_r0 = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 1);
    const int acc_r1 = acc_r0 + 2;
    const int acc_c0 = (lane & 8) + (lane & 2);
    const int acc_c1 = acc_c0 + 4;

    const int xr0 = tid >> 2;
    const int xr1 = xr0 + 64;
    const int xc = (tid & 3) * 16;
    const bool x_ok0 = (xr0 < rows);
    const bool x_ok1 = (xr1 < rows);
    const int tok0 = x_ok0 ? exp_tok[m0 + xr0] : 0;
    const int tok1 = x_ok1 ? exp_tok[m0 + xr1] : 0;
    const __half* x_row0 = x_norm_f16 + (size_t) tok0 * n_embd + xc;
    const __half* x_row1 = x_norm_f16 + (size_t) tok1 * n_embd + xc;

    const int wr = tid >> 2;
    const int sb = tid & 3;
    const size_t row_bytes = (size_t) (n_embd / 256) * 144;
    const uint8_t* wg_row = gate_exps + (size_t) e * gate_exp_bytes + (size_t) (n0 + wr) * row_bytes;
    const uint8_t* wu_row = up_exps   + (size_t) e * up_exp_bytes   + (size_t) (n0 + wr) * row_bytes;

    float acc_g[4][8], acc_u[4][8];
    #pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { acc_g[mr][i] = 0.0f; acc_u[mr][i] = 0.0f; }
    }

    const __half* sx_r0  = sx   + (wm * 64 + qa_row) * LD;
    const __half* swg_r0 = sw_g + (wn * 16 + kb_row) * LD;
    const __half* swu_r0 = sw_u + (wn * 16 + kb_row) * LD;

    // Prologue: load tile k0 = 0
    uint4 nx0a = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(x_row0))     : make_uint4(0, 0, 0, 0);
    uint4 nx0b = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(x_row0 + 8)) : make_uint4(0, 0, 0, 0);
    uint4 nx1a = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(x_row1))     : make_uint4(0, 0, 0, 0);
    uint4 nx1b = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(x_row1 + 8)) : make_uint4(0, 0, 0, 0);
    Q4KSub16Prefetch ng = prefetch_q4k_sub16(wg_row, 0, sb);
    Q4KSub16Prefetch nu = prefetch_q4k_sub16(wu_row, 0, sb);

    *reinterpret_cast<uint4*>(sx + xr0 * LD + xc)     = nx0a;
    *reinterpret_cast<uint4*>(sx + xr0 * LD + xc + 8) = nx0b;
    *reinterpret_cast<uint4*>(sx + xr1 * LD + xc)     = nx1a;
    *reinterpret_cast<uint4*>(sx + xr1 * LD + xc + 8) = nx1b;
    store_q4k_sub16(ng, sw_g + wr * LD + sb * 16);
    store_q4k_sub16(nu, sw_u + wr * LD + sb * 16);
    __syncthreads();

    for (int k0 = 0; k0 < n_embd; k0 += 64) {
        const int knext = k0 + 64;
        const bool has_next = (knext < n_embd);
        // Issue next K-tile LDG into registers BEFORE HMMA -> overlapped with Tensor Core compute!
        if (has_next) {
            nx0a = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(x_row0 + knext))     : make_uint4(0, 0, 0, 0);
            nx0b = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(x_row0 + knext + 8)) : make_uint4(0, 0, 0, 0);
            nx1a = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(x_row1 + knext))     : make_uint4(0, 0, 0, 0);
            nx1b = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(x_row1 + knext + 8)) : make_uint4(0, 0, 0, 0);
            ng = prefetch_q4k_sub16(wg_row, knext, sb);
            nu = prefetch_q4k_sub16(wu_row, knext, sb);
        }

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            const uint4 bg = *reinterpret_cast<const uint4*>(swg_r0 + kk);
            const uint4 bu = *reinterpret_cast<const uint4*>(swu_r0 + kk);
            #pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                const uint4 a = *reinterpret_cast<const uint4*>(sx_r0 + mr * 16 * LD + kk);
                hmma_m8n8k4_rc(acc_g[mr], a.x, a.y, bg.x, bg.y);
                hmma_m8n8k4_rc(acc_u[mr], a.x, a.y, bu.x, bu.y);
                hmma_m8n8k4_rc(acc_g[mr], a.z, a.w, bg.z, bg.w);
                hmma_m8n8k4_rc(acc_u[mr], a.z, a.w, bu.z, bu.w);
            }
        }
        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(sx + xr0 * LD + xc)     = nx0a;
            *reinterpret_cast<uint4*>(sx + xr0 * LD + xc + 8) = nx0b;
            *reinterpret_cast<uint4*>(sx + xr1 * LD + xc)     = nx1a;
            *reinterpret_cast<uint4*>(sx + xr1 * LD + xc + 8) = nx1b;
            store_q4k_sub16(ng, sw_g + wr * LD + sb * 16);
            store_q4k_sub16(nu, sw_u + wr * LD + sb * 16);
            __syncthreads();
        }
    }

    auto swiglu_cl = [&](float g, float u) -> __half {
        g = fminf(fmaxf(g, -clamp_lim), clamp_lim);
        u = fminf(fmaxf(u, -clamp_lim), clamp_lim);
        return __float2half_rn((g / (1.0f + __expf(-g))) * u);
    };

    const int col0 = n0 + wn * 16 + acc_c0;
    const int col1 = n0 + wn * 16 + acc_c1;
    #pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int r0 = wm * 64 + mr * 16 + acc_r0;
        const int r1 = wm * 64 + mr * 16 + acc_r1;
        if (r0 < rows) {
            __half* dst = out_h16 + (size_t) (m0 + r0) * n_ff;
            *reinterpret_cast<__half2*>(dst + col0) = __halves2half2(swiglu_cl(acc_g[mr][0], acc_u[mr][0]), swiglu_cl(acc_g[mr][1], acc_u[mr][1]));
            *reinterpret_cast<__half2*>(dst + col1) = __halves2half2(swiglu_cl(acc_g[mr][4], acc_u[mr][4]), swiglu_cl(acc_g[mr][5], acc_u[mr][5]));
        }
        if (r1 < rows) {
            __half* dst = out_h16 + (size_t) (m0 + r1) * n_ff;
            *reinterpret_cast<__half2*>(dst + col0) = __halves2half2(swiglu_cl(acc_g[mr][2], acc_u[mr][2]), swiglu_cl(acc_g[mr][3], acc_u[mr][3]));
            *reinterpret_cast<__half2*>(dst + col1) = __halves2half2(swiglu_cl(acc_g[mr][6], acc_u[mr][6]), swiglu_cl(acc_g[mr][7], acc_u[mr][7]));
        }
    }
}

// Fused Down GEMM (Q4_K WT=12 or Q6_K WT=14) + Weighted Scatter atomicAdd (BM=128, BN=128, SM70 Software Pipelined for Q4_K)
template <int WT>
__global__ void __launch_bounds__(256, 2)
k_moe_prefill_down_hmma(const uint8_t* __restrict__ down_exps,
                        const __half* __restrict__ h_f16,          // [tot_slots, n_ff]
                        const int32_t* __restrict__ tile_exp,
                        const int32_t* __restrict__ tile_m0,
                        const int32_t* __restrict__ tile_m1,
                        const int32_t* __restrict__ d_n_tiles,
                        const int32_t* __restrict__ exp_tok,       // [tot_slots]
                        const float* __restrict__ exp_w,           // [tot_slots]
                        float* __restrict__ ffn_out,               // [T, n_embd]
                        int n_ff, int n_embd,
                        size_t down_exp_bytes) {
    const int tid_m = blockIdx.y;
    if (tid_m >= d_n_tiles[0]) return;
    const int e = tile_exp[tid_m];
    const int m0 = tile_m0[tid_m];
    const int m1 = tile_m1[tid_m];
    const int rows = m1 - m0;
    const int n0 = blockIdx.x * 128;

    constexpr int LD = 72;
    __shared__ __align__(16) __half sx[128 * LD];
    __shared__ __align__(16) __half sw[128 * LD];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const int qa_row = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 3);
    const int kb_row = ((lane & 16) >> 2) + (lane & 8) + (lane & 3);
    const int acc_r0 = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 1);
    const int acc_r1 = acc_r0 + 2;
    const int acc_c0 = (lane & 8) + (lane & 2);
    const int acc_c1 = acc_c0 + 4;

    const int xr0 = tid >> 2;
    const int xr1 = xr0 + 64;
    const int xc = (tid & 3) * 16;
    const bool x_ok0 = (xr0 < rows);
    const bool x_ok1 = (xr1 < rows);
    const __half* h_row0 = h_f16 + (size_t) (m0 + xr0) * n_ff + xc;
    const __half* h_row1 = h_f16 + (size_t) (m0 + xr1) * n_ff + xc;

    const int wr0 = tid >> 2;
    const int sb  = tid & 3;
    constexpr size_t BLK_B = (WT == 12) ? 144 : 210;
    const size_t row_bytes = (size_t) (n_ff / 256) * BLK_B;
    const uint8_t* w_base = down_exps + (size_t) e * down_exp_bytes;
    const uint8_t* w_row0 = w_base + (size_t) (n0 + wr0) * row_bytes;
    const uint8_t* w_row1 = w_base + (size_t) (n0 + 64 + wr0) * row_bytes;

    float acc[4][2][8];
    #pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        #pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[mr][nr][i] = 0.0f;
        }
    }

    const __half* sx_r0  = sx + (wm * 64 + qa_row) * LD;
    const __half* sw_r0  = sw + (wn * 32 + kb_row) * LD;
    const __half* sw_r1  = sw + (wn * 32 + 16 + kb_row) * LD;

    if constexpr (WT == 12) {
        uint4 nx0a = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(h_row0))     : make_uint4(0, 0, 0, 0);
        uint4 nx0b = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(h_row0 + 8)) : make_uint4(0, 0, 0, 0);
        uint4 nx1a = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(h_row1))     : make_uint4(0, 0, 0, 0);
        uint4 nx1b = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(h_row1 + 8)) : make_uint4(0, 0, 0, 0);
        Q4KSub16Prefetch nw0 = prefetch_q4k_sub16(w_row0, 0, sb);
        Q4KSub16Prefetch nw1 = prefetch_q4k_sub16(w_row1, 0, sb);
        *reinterpret_cast<uint4*>(sx + xr0 * LD + xc)     = nx0a;
        *reinterpret_cast<uint4*>(sx + xr0 * LD + xc + 8) = nx0b;
        *reinterpret_cast<uint4*>(sx + xr1 * LD + xc)     = nx1a;
        *reinterpret_cast<uint4*>(sx + xr1 * LD + xc + 8) = nx1b;
        store_q4k_sub16(nw0, sw + wr0 * LD + sb * 16);
        store_q4k_sub16(nw1, sw + (64 + wr0) * LD + sb * 16);
        __syncthreads();

        for (int k0 = 0; k0 < n_ff; k0 += 64) {
            const int knext = k0 + 64;
            const bool has_next = (knext < n_ff);
            if (has_next) {
                nx0a = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(h_row0 + knext))     : make_uint4(0, 0, 0, 0);
                nx0b = x_ok0 ? __ldg(reinterpret_cast<const uint4*>(h_row0 + knext + 8)) : make_uint4(0, 0, 0, 0);
                nx1a = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(h_row1 + knext))     : make_uint4(0, 0, 0, 0);
                nx1b = x_ok1 ? __ldg(reinterpret_cast<const uint4*>(h_row1 + knext + 8)) : make_uint4(0, 0, 0, 0);
                nw0 = prefetch_q4k_sub16(w_row0, knext, sb);
                nw1 = prefetch_q4k_sub16(w_row1, knext, sb);
            }
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(sw_r0 + kk);
                const uint4 b1 = *reinterpret_cast<const uint4*>(sw_r1 + kk);
                #pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sx_r0 + mr * 16 * LD + kk);
                    hmma_m8n8k4_rc(acc[mr][0], a.x, a.y, b0.x, b0.y);
                    hmma_m8n8k4_rc(acc[mr][1], a.x, a.y, b1.x, b1.y);
                    hmma_m8n8k4_rc(acc[mr][0], a.z, a.w, b0.z, b0.w);
                    hmma_m8n8k4_rc(acc[mr][1], a.z, a.w, b1.z, b1.w);
                }
            }
            if (has_next) {
                __syncthreads();
                *reinterpret_cast<uint4*>(sx + xr0 * LD + xc)     = nx0a;
                *reinterpret_cast<uint4*>(sx + xr0 * LD + xc + 8) = nx0b;
                *reinterpret_cast<uint4*>(sx + xr1 * LD + xc)     = nx1a;
                *reinterpret_cast<uint4*>(sx + xr1 * LD + xc + 8) = nx1b;
                store_q4k_sub16(nw0, sw + wr0 * LD + sb * 16);
                store_q4k_sub16(nw1, sw + (64 + wr0) * LD + sb * 16);
                __syncthreads();
            }
        }
    } else {
        // Phase 35a: SM70 Software Pipelining for Q6_K Down (overlaps next K-tile LDG.E.U16 with current HMMA.884!)
        if (x_ok0) {
            *reinterpret_cast<uint4*>(sx + xr0 * LD + xc)     = __ldg(reinterpret_cast<const uint4*>(h_row0));
            *reinterpret_cast<uint4*>(sx + xr0 * LD + xc + 8) = __ldg(reinterpret_cast<const uint4*>(h_row0 + 8));
        } else {
            *reinterpret_cast<uint4*>(sx + xr0 * LD + xc)     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sx + xr0 * LD + xc + 8) = make_uint4(0, 0, 0, 0);
        }
        if (x_ok1) {
            *reinterpret_cast<uint4*>(sx + xr1 * LD + xc)     = __ldg(reinterpret_cast<const uint4*>(h_row1));
            *reinterpret_cast<uint4*>(sx + xr1 * LD + xc + 8) = __ldg(reinterpret_cast<const uint4*>(h_row1 + 8));
        } else {
            *reinterpret_cast<uint4*>(sx + xr1 * LD + xc)     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sx + xr1 * LD + xc + 8) = make_uint4(0, 0, 0, 0);
        }
        dq_q6k_sub16_store(w_row0, 0, sb, sw + wr0 * LD + sb * 16);
        dq_q6k_sub16_store(w_row1, 0, sb, sw + (64 + wr0) * LD + sb * 16);
        __syncthreads();

        for (int k0 = 0; k0 < n_ff; k0 += 64) {
            const bool has_next = (k0 + 64 < n_ff);
            uint4 nx0a = make_uint4(0, 0, 0, 0), nx0b = make_uint4(0, 0, 0, 0);
            uint4 nx1a = make_uint4(0, 0, 0, 0), nx1b = make_uint4(0, 0, 0, 0);
            Q6KSub16Prefetch nw0, nw1;
            if (has_next) {
                const int kn = k0 + 64;
                if (x_ok0) {
                    nx0a = __ldg(reinterpret_cast<const uint4*>(h_row0 + kn));
                    nx0b = __ldg(reinterpret_cast<const uint4*>(h_row0 + kn + 8));
                }
                if (x_ok1) {
                    nx1a = __ldg(reinterpret_cast<const uint4*>(h_row1 + kn));
                    nx1b = __ldg(reinterpret_cast<const uint4*>(h_row1 + kn + 8));
                }
                nw0 = prefetch_q6k_sub16(w_row0, kn, sb);
                nw1 = prefetch_q6k_sub16(w_row1, kn, sb);
            }
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                const uint4 b0 = *reinterpret_cast<const uint4*>(sw_r0 + kk);
                const uint4 b1 = *reinterpret_cast<const uint4*>(sw_r1 + kk);
                #pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sx_r0 + mr * 16 * LD + kk);
                    hmma_m8n8k4_rc(acc[mr][0], a.x, a.y, b0.x, b0.y);
                    hmma_m8n8k4_rc(acc[mr][1], a.x, a.y, b1.x, b1.y);
                    hmma_m8n8k4_rc(acc[mr][0], a.z, a.w, b0.z, b0.w);
                    hmma_m8n8k4_rc(acc[mr][1], a.z, a.w, b1.z, b1.w);
                }
            }
            if (has_next) {
                __syncthreads();
                *reinterpret_cast<uint4*>(sx + xr0 * LD + xc)     = nx0a;
                *reinterpret_cast<uint4*>(sx + xr0 * LD + xc + 8) = nx0b;
                *reinterpret_cast<uint4*>(sx + xr1 * LD + xc)     = nx1a;
                *reinterpret_cast<uint4*>(sx + xr1 * LD + xc + 8) = nx1b;
                store_q6k_sub16(nw0, sw + wr0 * LD + sb * 16);
                store_q6k_sub16(nw1, sw + (64 + wr0) * LD + sb * 16);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int r0 = wm * 64 + mr * 16 + acc_r0;
        const int r1 = wm * 64 + mr * 16 + acc_r1;
        if (r0 < rows) {
            const int tok = exp_tok[m0 + r0];
            const float w = exp_w[m0 + r0];
            float* dst = ffn_out + (size_t) tok * n_embd;
            #pragma unroll
            for (int nr = 0; nr < 2; ++nr) {
                const int c0 = n0 + wn * 32 + nr * 16 + acc_c0;
                const int c1 = n0 + wn * 32 + nr * 16 + acc_c1;
                atomicAdd(dst + c0,     acc[mr][nr][0] * w);
                atomicAdd(dst + c0 + 1, acc[mr][nr][1] * w);
                atomicAdd(dst + c1,     acc[mr][nr][4] * w);
                atomicAdd(dst + c1 + 1, acc[mr][nr][5] * w);
            }
        }
        if (r1 < rows) {
            const int tok = exp_tok[m0 + r1];
            const float w = exp_w[m0 + r1];
            float* dst = ffn_out + (size_t) tok * n_embd;
            #pragma unroll
            for (int nr = 0; nr < 2; ++nr) {
                const int c0 = n0 + wn * 32 + nr * 16 + acc_c0;
                const int c1 = n0 + wn * 32 + nr * 16 + acc_c1;
                atomicAdd(dst + c0,     acc[mr][nr][2] * w);
                atomicAdd(dst + c0 + 1, acc[mr][nr][3] * w);
                atomicAdd(dst + c1,     acc[mr][nr][6] * w);
                atomicAdd(dst + c1 + 1, acc[mr][nr][7] * w);
            }
        }
    }
}


// ==================== Phase 38b: Single-CTA GVR / 3-Pass SMEM 2048-Bin Exact Top-K ====================
// Replaces 9-11 global-memory radix launches per MLA layer (-72 to -80 launches/tok!) with ONE launch (<<<1, 512>>>)!
// 100% bit-exact Top-K, CUDA-Graph safe (supports d_pos pointer), zero global atomics, 8 KB SMEM!
// Phase 46a: V100 FP16 Tensor-Core (WMMA 16x16x16) Split-K Decode Flash-MLA Q8_0!
// Grid: split_k (64 CTAs on 80 SMs -> at top_k=2048, each CTA processes EXACTLY ONE 32-key tile!), Block: 256 (8 warps)
// Dynamic SMEM: 87,040 B (same as Prefill k_flash_mla_sparse_wmma_q8). Writes part_out as [split_k, 32, 512] for direct WMMA store!
__global__ void __launch_bounds__(256, 1)
k_mla_decode_splitk_wmma_q8(const float* __restrict__ Qcur,      // [32, 576]
                            const int8_t* __restrict__ kv_q,     // [max_ctx, 576]
                            const __half* __restrict__ kv_s,     // [max_ctx, 18]
                            const int32_t* __restrict__ sel_idx, // [n_sel] or nullptr
                            float* __restrict__ part_out,        // [split_k, 32, 512]
                            float* __restrict__ part_m,          // [32, split_k]
                            float* __restrict__ part_l,          // [32, split_k]
                            int n_sel_fixed,
                            const int32_t* __restrict__ d_pos,
                            int split_k,
                            float kq_scale) {
    using namespace nvcuda;
    extern __shared__ char smem_raw[];
    __half*  sh_q     = reinterpret_cast<__half*>(smem_raw);
    __half*  sh_kv    = sh_q + 32 * 584;
    float*   sh_s0    = reinterpret_cast<float*>(sh_kv + 32 * 584);
    float*   sh_s1    = sh_s0 + 32 * 36;
    __half*  sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);
    float*   sh_m     = reinterpret_cast<float*>(sh_p + 32 * 40);
    float*   sh_l     = sh_m + 32;
    float*   sh_alpha = sh_l + 32;
    int32_t* sh_idx   = reinterpret_cast<int32_t*>(sh_alpha + 32);

    const int sp      = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int n_sel = (sel_idx != nullptr) ? n_sel_fixed : (d_pos ? ((*d_pos) + 1) : n_sel_fixed);
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0    = sp * chunk;
    const int s1    = min(n_sel, s0 + chunk);

    if (s0 >= s1) {
        if (tid < 32) {
            part_m[tid * split_k + sp] = -1e30f;
            part_l[tid * split_k + sp] = 0.0f;
        }
        return;
    }

    // 1. Load Qcur[32, 576] -> sh_q[32, 584] as FP16
    for (int i = tid; i < 32 * 288; i += 256) {
        const int r = i / 288;
        const int c = (i - r * 288) * 2;
        const float2 q2 = __ldg(reinterpret_cast<const float2*>(Qcur + r * 576 + c));
        *reinterpret_cast<__half2*>(sh_q + r * 584 + c) = __float22half2_rn(q2);
    }
    if (tid < 32) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    const int m_tile = warp_id >> 2;
    const int v_grp  = warp_id & 3;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) wmma::fill_fragment(o_frag[vt], 0.0f);

    const int r0 = m_tile * 16 + (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;
    const int sm_tile = (warp_id >> 1) & 1;
    const int sn_tile = warp_id & 1;
    const int sk_half = warp_id >> 2;
    __syncthreads();

    for (int k0 = s0; k0 < s1; k0 += 32) {
        const int nb = min(32, s1 - k0);
        if (tid < 32) {
            sh_idx[tid] = (tid < nb) ? (sel_idx ? __ldg(sel_idx + k0 + tid) : (k0 + tid)) : 0;
        }
        __syncthreads();

        {
            const int blk4  = lane >> 3;
            const int sub8  = lane & 7;
            const int blk2  = lane >> 4;
            const int sub16 = lane & 15;
            #pragma unroll
            for (int r = warp_id; r < 32; r += 8) {
                const int pos = sh_idx[r];
                const int8_t* q_row = kv_q + (size_t) pos * 576;
                const __half* s_row = kv_s + (size_t) pos * 18;
                __half* dst = sh_kv + r * 584;
                #pragma unroll
                for (int b = 0; b < 16; b += 4) {
                    const int bb = b + blk4;
                    const float sc = __half2float(__ldg(s_row + bb));
                    const char4 v = __ldg(reinterpret_cast<const char4*>(q_row + bb * 32) + sub8);
                    __half2 h0 = __halves2half2(__float2half_rn((float) v.x * sc), __float2half_rn((float) v.y * sc));
                    __half2 h1 = __halves2half2(__float2half_rn((float) v.z * sc), __float2half_rn((float) v.w * sc));
                    uint2 u;
                    u.x = *reinterpret_cast<const uint32_t*>(&h0);
                    u.y = *reinterpret_cast<const uint32_t*>(&h1);
                    reinterpret_cast<uint2*>(dst + bb * 32)[sub8] = u;
                }
                {
                    const int bb = 16 + blk2;
                    const float sc = __half2float(__ldg(s_row + bb));
                    const char2 v = __ldg(reinterpret_cast<const char2*>(q_row + bb * 32) + sub16);
                    reinterpret_cast<__half2*>(dst + bb * 32)[sub16] =
                        __halves2half2(__float2half_rn((float) v.x * sc), __float2half_rn((float) v.y * sc));
                }
            }
        }
        __syncthreads();

        // Phase 53a: Direct PTX HMMA.884 + LDS.128 Score GEMM S[32,32] = Q[32,576] @ K[32,576]^T
        {
            const int qa_row = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 3);
            const int kb_row = ((lane & 16) >> 2) + (lane & 8) + (lane & 3);
            const int acc_r0 = ((lane & 16) >> 2) + ((lane & 4) << 1) + (lane & 1);
            const int acc_c0 = (lane & 8) + (lane & 2);
            float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int k_start = sk_half * 288;
            const __half* sq_r = sh_q  + (sm_tile * 16 + qa_row) * 584 + k_start;
            const __half* sk_r = sh_kv + (sn_tile * 16 + kb_row) * 584 + k_start;
            #pragma unroll 4
            for (int kk = 0; kk < 288; kk += 8) {
                const uint4 a = *reinterpret_cast<const uint4*>(sq_r + kk);
                const uint4 b = *reinterpret_cast<const uint4*>(sk_r + kk);
                hmma_m8n8k4_rc(s_acc, a.x, a.y, b.x, b.y);
                hmma_m8n8k4_rc(s_acc, a.z, a.w, b.z, b.w);
            }
            float* s_dst = (sk_half == 0) ? sh_s0 : sh_s1;
            const int sr0 = sm_tile * 16 + acc_r0;
            const int sr1 = sr0 + 2;
            const int sc0 = sn_tile * 16 + acc_c0;
            const int sc1 = sc0 + 4;
            *reinterpret_cast<float2*>(s_dst + sr0 * 36 + sc0) = make_float2(s_acc[0], s_acc[1]);
            *reinterpret_cast<float2*>(s_dst + sr0 * 36 + sc1) = make_float2(s_acc[4], s_acc[5]);
            *reinterpret_cast<float2*>(s_dst + sr1 * 36 + sc0) = make_float2(s_acc[2], s_acc[3]);
            *reinterpret_cast<float2*>(s_dst + sr1 * 36 + sc1) = make_float2(s_acc[6], s_acc[7]);
        }
        __syncthreads();

        {
            const int h   = tid >> 3;
            const int sub = tid & 7;
            const int c   = sub * 4;
            const float v0 = (c + 0 < nb) ? (sh_s0[h * 36 + c + 0] + sh_s1[h * 36 + c + 0]) * kq_scale : -1e30f;
            const float v1 = (c + 1 < nb) ? (sh_s0[h * 36 + c + 1] + sh_s1[h * 36 + c + 1]) * kq_scale : -1e30f;
            const float v2 = (c + 2 < nb) ? (sh_s0[h * 36 + c + 2] + sh_s1[h * 36 + c + 2]) * kq_scale : -1e30f;
            const float v3 = (c + 3 < nb) ? (sh_s0[h * 36 + c + 3] + sh_s1[h * 36 + c + 3]) * kq_scale : -1e30f;
            float rmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = __expf(m_old - m_new);
            const float p0 = (c + 0 < nb) ? __expf(v0 - m_new) : 0.0f;
            const float p1 = (c + 1 < nb) ? __expf(v1 - m_new) : 0.0f;
            const float p2 = (c + 2 < nb) ? __expf(v2 - m_new) : 0.0f;
            const float p3 = (c + 3 < nb) ? __expf(v3 - m_new) : 0.0f;

            *reinterpret_cast<__half2*>(sh_p + h * 40 + c)     = __halves2half2(__float2half(p0), __float2half(p1));
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c + 2) = __halves2half2(__float2half(p2), __float2half(p3));

            float rl = p0 + p1 + p2 + p3;
            rl += __shfl_xor_sync(0xffffffffu, rl, 4);
            rl += __shfl_xor_sync(0xffffffffu, rl, 2);
            rl += __shfl_xor_sync(0xffffffffu, rl, 1);

            if (sub == 0) {
                sh_m[h]     = m_new;
                sh_l[h]     = sh_l[h] * alpha + rl;
                sh_alpha[h] = alpha;
            }
        }
        __syncthreads();

        if (k0 > s0) {
            const float a0 = sh_alpha[r0];
            const float a1 = sh_alpha[r1];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) {
                o_frag[vt].x[0] *= a0; o_frag[vt].x[1] *= a0; o_frag[vt].x[4] *= a0; o_frag[vt].x[5] *= a0;
                o_frag[vt].x[2] *= a1; o_frag[vt].x[3] *= a1; o_frag[vt].x[6] *= a1; o_frag[vt].x[7] *= a1;
            }
        }
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
            wmma::load_matrix_sync(pa, sh_p + (m_tile * 16) * 40 + kk, 40);
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, sh_kv + kk * 584 + (v_grp * 8 + vt) * 16, 584);
                wmma::mma_sync(o_frag[vt], pa, vb, o_frag[vt]);
            }
        }
        if (k0 + 32 < s1) __syncthreads();
    }

    if (tid < 32) {
        part_m[tid * split_k + sp] = sh_m[tid];
        part_l[tid * split_k + sp] = sh_l[tid];
    }
    float* out_sp = part_out + (size_t) sp * (32 * 512) + (m_tile * 16) * 512;
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) {
        wmma::store_matrix_sync(out_sp + (v_grp * 8 + vt) * 16, o_frag[vt], 512, wmma::mem_row_major);
    }
}

// Phase 49b: V100 FP16 Tensor-Core (WMMA 16x16x16) Split-K Decode Flash-MLA FP16 KV!
__global__ void __launch_bounds__(256, 1)
k_mla_decode_splitk_wmma_f16(const float* __restrict__ Qcur,      // [32, 576]
                             const __half* __restrict__ kv_cache, // [max_ctx, 576]
                             const int32_t* __restrict__ sel_idx, // [n_sel] or nullptr
                             float* __restrict__ part_out,        // [split_k, 32, 512]
                             float* __restrict__ part_m,          // [32, split_k]
                             float* __restrict__ part_l,          // [32, split_k]
                             int n_sel_fixed,
                             const int32_t* __restrict__ d_pos,
                             int split_k,
                             float kq_scale) {
    using namespace nvcuda;
    extern __shared__ char smem_raw[];
    __half*  sh_q     = reinterpret_cast<__half*>(smem_raw);
    __half*  sh_kv    = sh_q + 32 * 584;
    float*   sh_s0    = reinterpret_cast<float*>(sh_kv + 32 * 584);
    float*   sh_s1    = sh_s0 + 32 * 36;
    __half*  sh_p     = reinterpret_cast<__half*>(sh_s1 + 32 * 36);
    float*   sh_m     = reinterpret_cast<float*>(sh_p + 32 * 40);
    float*   sh_l     = sh_m + 32;
    float*   sh_alpha = sh_l + 32;
    int32_t* sh_idx   = reinterpret_cast<int32_t*>(sh_alpha + 32);

    const int sp      = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int n_sel = (sel_idx != nullptr) ? n_sel_fixed : (d_pos ? ((*d_pos) + 1) : n_sel_fixed);
    const int chunk = (n_sel + split_k - 1) / split_k;
    const int s0    = sp * chunk;
    const int s1    = min(n_sel, s0 + chunk);

    if (s0 >= s1) {
        if (tid < 32) {
            part_m[tid * split_k + sp] = -1e30f;
            part_l[tid * split_k + sp] = 0.0f;
        }
        return;
    }

    for (int i = tid; i < 32 * 288; i += 256) {
        const int r = i / 288;
        const int c = (i - r * 288) * 2;
        const float2 q2 = __ldg(reinterpret_cast<const float2*>(Qcur + r * 576 + c));
        *reinterpret_cast<__half2*>(sh_q + r * 584 + c) = __float22half2_rn(q2);
    }
    if (tid < 32) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    const int m_tile = warp_id >> 2;
    const int v_grp  = warp_id & 3;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) wmma::fill_fragment(o_frag[vt], 0.0f);

    const int r0 = m_tile * 16 + (((lane & 16) >> 2) | ((lane & 4) << 1) | (lane & 1));
    const int r1 = r0 + 2;
    const int sm_tile = (warp_id >> 1) & 1;
    const int sn_tile = warp_id & 1;
    const int sk_half = warp_id >> 2;
    __syncthreads();

    for (int k0 = s0; k0 < s1; k0 += 32) {
        const int nb = min(32, s1 - k0);
        if (tid < 32) {
            sh_idx[tid] = (tid < nb) ? (sel_idx ? __ldg(sel_idx + k0 + tid) : (k0 + tid)) : 0;
        }
        __syncthreads();

        // Direct 128-bit uint4 (8 halves) coalesced FP16 KV load: 576 halves = 72 uint4/row!
        for (int r = warp_id; r < 32; r += 8) {
            const int pos = sh_idx[r];
            const uint4* src4 = reinterpret_cast<const uint4*>(kv_cache + (size_t) pos * 576);
            uint4* dst4 = reinterpret_cast<uint4*>(sh_kv + r * 584);
            #pragma unroll
            for (int c = lane; c < 72; c += 32) dst4[c] = __ldg(src4 + c);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        const int k_start = sk_half * 288;
        const int k_end   = k_start + 288;
        #pragma unroll 4
        for (int kk = k_start; kk < k_end; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
            wmma::load_matrix_sync(qa, sh_q + (sm_tile * 16) * 584 + kk, 584);
            wmma::load_matrix_sync(kb, sh_kv + (sn_tile * 16) * 584 + kk, 584);
            wmma::mma_sync(s_frag, qa, kb, s_frag);
        }
        float* s_dst = (sk_half == 0) ? sh_s0 : sh_s1;
        wmma::store_matrix_sync(s_dst + (sm_tile * 16) * 36 + sn_tile * 16, s_frag, 36, wmma::mem_row_major);
        __syncthreads();

        {
            const int h   = tid >> 3;
            const int sub = tid & 7;
            const int c   = sub * 4;
            const float v0 = (c + 0 < nb) ? (sh_s0[h * 36 + c + 0] + sh_s1[h * 36 + c + 0]) * kq_scale : -1e30f;
            const float v1 = (c + 1 < nb) ? (sh_s0[h * 36 + c + 1] + sh_s1[h * 36 + c + 1]) * kq_scale : -1e30f;
            const float v2 = (c + 2 < nb) ? (sh_s0[h * 36 + c + 2] + sh_s1[h * 36 + c + 2]) * kq_scale : -1e30f;
            const float v3 = (c + 3 < nb) ? (sh_s0[h * 36 + c + 3] + sh_s1[h * 36 + c + 3]) * kq_scale : -1e30f;
            float rmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));

            const float m_old = sh_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = __expf(m_old - m_new);
            const float p0 = (c + 0 < nb) ? __expf(v0 - m_new) : 0.0f;
            const float p1 = (c + 1 < nb) ? __expf(v1 - m_new) : 0.0f;
            const float p2 = (c + 2 < nb) ? __expf(v2 - m_new) : 0.0f;
            const float p3 = (c + 3 < nb) ? __expf(v3 - m_new) : 0.0f;

            *reinterpret_cast<__half2*>(sh_p + h * 40 + c)     = __halves2half2(__float2half(p0), __float2half(p1));
            *reinterpret_cast<__half2*>(sh_p + h * 40 + c + 2) = __halves2half2(__float2half(p2), __float2half(p3));

            float rl = p0 + p1 + p2 + p3;
            rl += __shfl_xor_sync(0xffffffffu, rl, 4);
            rl += __shfl_xor_sync(0xffffffffu, rl, 2);
            rl += __shfl_xor_sync(0xffffffffu, rl, 1);

            if (sub == 0) {
                sh_m[h]     = m_new;
                sh_l[h]     = sh_l[h] * alpha + rl;
                sh_alpha[h] = alpha;
            }
        }
        __syncthreads();

        if (k0 > s0) {
            const float a0 = sh_alpha[r0];
            const float a1 = sh_alpha[r1];
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) {
                o_frag[vt].x[0] *= a0; o_frag[vt].x[1] *= a0; o_frag[vt].x[4] *= a0; o_frag[vt].x[5] *= a0;
                o_frag[vt].x[2] *= a1; o_frag[vt].x[3] *= a1; o_frag[vt].x[6] *= a1; o_frag[vt].x[7] *= a1;
            }
        }
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
            wmma::load_matrix_sync(pa, sh_p + (m_tile * 16) * 40 + kk, 40);
            #pragma unroll
            for (int vt = 0; vt < 8; ++vt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, sh_kv + kk * 584 + (v_grp * 8 + vt) * 16, 584);
                wmma::mma_sync(o_frag[vt], pa, vb, o_frag[vt]);
            }
        }
        if (k0 + 32 < s1) __syncthreads();
    }

    if (tid < 32) {
        part_m[tid * split_k + sp] = sh_m[tid];
        part_l[tid * split_k + sp] = sh_l[tid];
    }
    float* out_sp = part_out + (size_t) sp * (32 * 512) + (m_tile * 16) * 512;
    #pragma unroll
    for (int vt = 0; vt < 8; ++vt) {
        wmma::store_matrix_sync(out_sp + (v_grp * 8 + vt) * 16, o_frag[vt], 512, wmma::mem_row_major);
    }
}

// Phase 46b: Parallel Merge for [split_k, 32, 512] WMMA Decode Flash-MLA output!
__global__ void k_mla_decode_merge_wmma_f32(const float* __restrict__ part_out,
                                            const float* __restrict__ part_m,
                                            const float* __restrict__ part_l,
                                            float* __restrict__ out,
                                            int split_k) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_w[64];
    __shared__ float s_m[64];
    __shared__ float s_l[64];
    __shared__ float s_inv_l;

    if (tid < 64) {
        s_m[tid] = (tid < split_k) ? __ldg(part_m + h * split_k + tid) : -1e30f;
        s_l[tid] = (tid < split_k) ? __ldg(part_l + h * split_k + tid) : 0.0f;
    }
    __syncthreads();

    if (tid < 32) {
        float mg = fmaxf(s_m[tid], s_m[tid + 32]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
        const float w0 = (s_l[tid] > 0.0f) ? __expf(s_m[tid] - mg) : 0.0f;
        const float w1 = (s_l[tid + 32] > 0.0f) ? __expf(s_m[tid + 32] - mg) : 0.0f;
        s_w[tid]      = w0;
        s_w[tid + 32] = w1;
        float lt = s_l[tid] * w0 + s_l[tid + 32] * w1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, off);
        if (tid == 0) s_inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const float* po_h = part_out + (size_t) h * 512;
    for (int sk = 0; sk < split_k; ++sk) {
        const float w = s_w[sk];
        if (w > 0.0f) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(po_h + (size_t) sk * (32 * 512) + 2 * tid));
            a0 += v.x * w;
            a1 += v.y * w;
        }
    }
    const float inv_l = s_inv_l;
    reinterpret_cast<float2*>(out + (size_t) h * 512)[tid] = make_float2(a0 * inv_l, a1 * inv_l);
}

// Phase 47c: 16-CTA Hardware-Cooperative Exact Top-K (16 SMs scan scores in parallel, 1 single launch!)
// 4-pass 256-bin radix in 1 KB SMEM + 16 KB scratch (g_hist[16*256 + 4]), 100% Bit-Exact & CUDA-Graph safe!
__global__ void __launch_bounds__(256, 2)
k_gvr_exact_topk_coop(const float* __restrict__ scores,
                      int seq_len_fixed,
                      const int32_t* __restrict__ d_pos,
                      int k,
                      uint32_t* __restrict__ g_hist, // [16 * 256 + 8] scratch
                      int32_t* __restrict__ sel_idx) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int bid = blockIdx.x;   // 0..15
    const int tid = threadIdx.x;  // 0..255
    const int gid = bid * 256 + tid;
    const int seq_len = d_pos ? ((*d_pos) + 1) : seq_len_fixed;

    if (seq_len <= k) {
        for (int i = gid; i < seq_len; i += 16 * 256) sel_idx[i] = i;
        return;
    }

    uint32_t* g_state = g_hist + 16 * 256; // [0]=prefix, [1]=mask, [2]=rem, [3]=out_cnt
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];

    if (bid == 0 && tid < 4) {
        g_state[tid] = (tid == 2) ? (uint32_t) k : 0u;
    }
    grid.sync();

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - p * 8;
        const uint32_t pref = g_state[0];
        const uint32_t mask = g_state[1];

        s_hist[tid] = 0u;
        __syncthreads();

        for (int i = gid; i < seq_len; i += 16 * 256) {
            const uint32_t ord = f32_to_ord(__ldg(scores + i));
            if ((ord & mask) == pref) {
                atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        g_hist[bid * 256 + tid] = s_hist[tid];
        grid.sync();

        if (bid == 0) {
            const int b = 255 - tid;
            uint32_t c = 0u;
            #pragma unroll
            for (int c_id = 0; c_id < 16; ++c_id) c += g_hist[c_id * 256 + b];

            const int warp = tid >> 5;
            const int lane = tid & 31;
            uint32_t val = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, val, off);
                if (lane >= off) val += n;
            }
            if (lane == 31) s_wsum[warp] = val;
            __syncthreads();
            if (warp == 0) {
                uint32_t wv = (lane < 8) ? s_wsum[lane] : 0u;
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const uint32_t n = __shfl_up_sync(0xffffffffu, wv, off);
                    if (lane >= off) wv += n;
                }
                if (lane < 8) s_wsum[lane] = wv;
            }
            __syncthreads();
            const uint32_t wbase = (warp > 0) ? s_wsum[warp - 1] : 0u;
            const uint32_t incl = wbase + val;
            const uint32_t excl = incl - c;
            const uint32_t rem  = g_state[2];
            if ((tid == 0 || excl < rem) && rem <= incl) {
                g_state[0] = pref | ((uint32_t) b << shift);
                g_state[1] = mask | (0xFFu << shift);
                g_state[2] = rem - excl;
            }
        }
        grid.sync();
    }

    const uint32_t thresh = g_state[0];
    for (int i = gid; i < seq_len; i += 16 * 256) {
        if (f32_to_ord(__ldg(scores + i)) > thresh) {
            const uint32_t pos = atomicAdd(&g_state[3], 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
    grid.sync();

    if ((int) g_state[3] < k) {
        for (int i = gid; i < seq_len; i += 16 * 256) {
            if (f32_to_ord(__ldg(scores + i)) == thresh) {
                const uint32_t pos = atomicAdd(&g_state[3], 1u);
                if ((int) pos < k) sel_idx[pos] = i;
            }
        }
    }
}

__global__ void __launch_bounds__(512, 1)
k_gvr_exact_topk_single_cta(const float* __restrict__ scores,
                            int seq_len_fixed,
                            const int32_t* __restrict__ d_pos,
                            int k,
                            int32_t* __restrict__ sel_idx) {
    const int seq_len = d_pos ? ((*d_pos) + 1) : seq_len_fixed;
    const int tid = threadIdx.x; // 0..511
    if (seq_len <= k) {
        for (int i = tid; i < seq_len; i += 512) sel_idx[i] = i;
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wsum[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rem;
    __shared__ uint32_t s_out_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = k;
        s_out_cnt = 0u;
    }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const uint32_t bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const int nbins_arr[3] = {2048, 2048, 1024};

    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t bm = bmasks[p];
        const int nb = nbins_arr[p];
        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;

        for (int b = tid; b < nb; b += 512) s_hist[b] = 0u;
        __syncthreads();

        for (int i = tid; i < seq_len; i += 512) {
            const uint32_t ord = f32_to_ord(__ldg(scores + i));
            if ((ord & mask) == pref) {
                atomicAdd(&s_hist[(ord >> shift) & bm], 1u);
            }
        }
        __syncthreads();

        // Parallel reversed prefix sum over nb bins (nb = 2048 or 1024; 4 or 2 bins/thread in descending order!)
        const int per_t = nb / 512; // 4 or 2
        const int base_rev = tid * per_t;
        uint32_t local_sum = 0u;
        uint32_t c_arr[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < per_t) {
                const int b = (nb - 1) - (base_rev + j);
                c_arr[j] = s_hist[b];
                local_sum += c_arr[j];
            }
        }
        // Warp inclusive scan over 16 warps (512 threads)
        const int warp = tid >> 5;
        const int lane = tid & 31;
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

        const uint32_t wbase = (warp > 0) ? s_wsum[warp - 1] : 0u;
        const uint32_t t_end = wbase + wv;
        const uint32_t t_beg = t_end - local_sum;
        const uint32_t rem = (uint32_t) s_rem;
        if ((tid == 0 || t_beg < rem) && rem <= t_end) {
            uint32_t run = t_beg;
            for (int j = 0; j < per_t; ++j) {
                const uint32_t prev = run;
                run += c_arr[j];
                if ((tid == 0 && j == 0 ? true : prev < rem) && rem <= run) {
                    const uint32_t chosen = (uint32_t) ((nb - 1) - (base_rev + j));
                    s_prefix = pref | (chosen << shift);
                    s_mask   = mask | (bm << shift);
                    s_rem    = (int) (rem - prev);
                    break;
                }
            }
        }
        __syncthreads();
    }

    // Emit pass 1: strictly > thresh
    const uint32_t thresh = s_prefix;
    for (int i = tid; i < seq_len; i += 512) {
        if (f32_to_ord(__ldg(scores + i)) > thresh) {
            const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int) pos < k) sel_idx[pos] = i;
        }
    }
    __syncthreads();

    // Emit pass 2: == thresh up to k
    if ((int) s_out_cnt < k) {
        for (int i = tid; i < seq_len; i += 512) {
            if (f32_to_ord(__ldg(scores + i)) == thresh) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if ((int) pos < k) sel_idx[pos] = i;
            }
        }
    }
}

__global__ void __launch_bounds__(512, 1)
k_gvr_exact_topk_batch_cta(const float* __restrict__ scores, int seq_stride, int sub_pos0, int k, int32_t* __restrict__ sel_idx) {
    const int t = blockIdx.x, seq_len = sub_pos0 + t + 1, tid = threadIdx.x;
    const float* sc_t = scores + (size_t) t * seq_stride;
    int32_t* out_t = sel_idx + (size_t) t * k;
    if (seq_len <= k) { for (int i = tid; i < seq_len; i += 512) out_t[i] = i; return; }
    __shared__ uint32_t s_hist[2048], s_wsum[16], s_prefix, s_mask, s_out_cnt;
    __shared__ int s_rem;
    if (tid == 0) { s_prefix = 0u; s_mask = 0u; s_rem = k; s_out_cnt = 0u; }
    __syncthreads();
    const int shifts[3] = {21, 10, 0}; const uint32_t bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu}; const int nbins_arr[3] = {2048, 2048, 1024};
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p], nb = nbins_arr[p];
        const uint32_t bm = bmasks[p], pref = s_prefix, mask = s_mask;
        for (int b = tid; b < nb; b += 512) s_hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < seq_len; i += 512) {
            const uint32_t ord = f32_to_ord(__ldg(sc_t + i));
            if ((ord & mask) == pref) atomicAdd(&s_hist[(ord >> shift) & bm], 1u);
        }
        __syncthreads();
        const int per_t = nb / 512, base_rev = tid * per_t;
        uint32_t local_sum = 0u, c_arr[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (j < per_t) { c_arr[j] = s_hist[(nb - 1) - (base_rev + j)]; local_sum += c_arr[j]; }
        const int warp = tid >> 5, lane = tid & 31;
        uint32_t wv = local_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { uint32_t n = __shfl_up_sync(0xffffffffu, wv, off); if (lane >= off) wv += n; }
        if (lane == 31) s_wsum[warp] = wv;
        __syncthreads();
        if (warp == 0) {
            uint32_t gv = (lane < 16) ? s_wsum[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) { uint32_t n = __shfl_up_sync(0xffffffffu, gv, off); if (lane >= off) gv += n; }
            if (lane < 16) s_wsum[lane] = gv;
        }
        __syncthreads();
        const uint32_t t_end = ((warp > 0) ? s_wsum[warp - 1] : 0u) + wv, t_beg = t_end - local_sum, rem = (uint32_t) s_rem;
        if ((tid == 0 || t_beg < rem) && rem <= t_end) {
            uint32_t run = t_beg;
            for (int j = 0; j < per_t; ++j) {
                const uint32_t prev = run; run += c_arr[j];
                if ((tid == 0 && j == 0 ? true : prev < rem) && rem <= run) {
                    s_prefix = pref | ((uint32_t)((nb - 1) - (base_rev + j)) << shift);
                    s_mask = mask | (bm << shift); s_rem = (int)(rem - prev); break;
                }
            }
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    for (int i = tid; i < seq_len; i += 512)
        if (f32_to_ord(__ldg(sc_t + i)) > thresh) { uint32_t pos = atomicAdd(&s_out_cnt, 1u); if ((int)pos < k) out_t[pos] = i; }
    __syncthreads();
    if ((int)s_out_cnt < k)
        for (int i = tid; i < seq_len; i += 512)
            if (f32_to_ord(__ldg(sc_t + i)) == thresh) { uint32_t pos = atomicAdd(&s_out_cnt, 1u); if ((int)pos < k) out_t[pos] = i; }
}

// Phase 50e: Prefill Fused Conv1D + SiLU + Q/K L2-Norm (replaces k_ssm_conv1d_silu_batch_par_f32 + k_gdn_qk_l2norm_batch_f32!)
// Grid: (conv_channels / 128, T), Block: 128 threads (1 CTA per head of 128 dims, float4 coalesced w_conv!)
__global__ void k_ssm_conv1d_silu_qk_l2norm_batch_f32(const float* __restrict__ conv_state, // [3, conv_ch]
                                                      const float* __restrict__ qkv,        // [T, conv_ch]
                                                      const float* __restrict__ w_conv,     // [conv_ch, 4]
                                                      float* __restrict__ conv_out,         // [T, conv_ch]
                                                      int conv_channels,
                                                      int n_qk_heads,
                                                      float eps) {
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int c   = h * 128 + tid;
    if (c >= conv_channels) return;

    auto get_s = [&](int dt) -> float {
        const int idx = t + dt; // dt in {-3, -2, -1, 0}
        if (idx < 0) return __ldg(conv_state + (size_t) (idx + 3) * conv_channels + c);
        return __ldg(qkv + (size_t) idx * conv_channels + c);
    };
    const float4 wc = __ldg(&reinterpret_cast<const float4*>(w_conv)[c]);
    const float acc = get_s(-3) * wc.x + get_s(-2) * wc.y + get_s(-1) * wc.z + get_s(0) * wc.w;
    float v = acc / (1.0f + __expf(-acc));

    if (h < n_qk_heads) {
        float sum = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        __shared__ float smem[4];
        if ((tid & 31) == 0) smem[tid >> 5] = sum;
        __syncthreads();
        if (tid < 32) {
            float s = (tid < 4) ? smem[tid] : 0.0f;
            s += __shfl_down_sync(0xffffffffu, s, 2);
            s += __shfl_down_sync(0xffffffffu, s, 1);
            if (tid == 0) smem[0] = rsqrtf(fmaxf(s, eps * eps));
        }
        __syncthreads();
        v *= smem[0];
    }
    conv_out[(size_t) t * conv_channels + c] = v;
}

}  // namespace strata::gigachat4

#include "gigachat4_gdn_chunk.cuh"

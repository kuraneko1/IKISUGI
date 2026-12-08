// src/haru/audio_head.cu - Pure C++/CUDA AudioProjector, MeanFlowHead, and TextIOHead (zero PyTorch).
#include "strata/haru/audio_head.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::haru {

namespace {

#define HARU_CK_CUDA(expr, err_str)                                                                    \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            (err_str) = std::string(#expr) + " failed: " + cudaGetErrorString(_e);                     \
            return false;                                                                              \
        }                                                                                              \
    } while (0)

#define HARU_CK_CUBLAS(expr, err_str)                                                                  \
    do {                                                                                               \
        cublasStatus_t _s = (expr);                                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                             \
            (err_str) = std::string(#expr) + " failed: cublas status " + std::to_string((int)_s);      \
            return false;                                                                              \
        }                                                                                              \
    } while (0)

// Row-major C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C[M, N]
// In column-major cuBLAS: C^T[N, M] = alpha * B^T[N, K]^T(=B_cm[K,N]^T) * A^T[K, M] + beta * C^T[N, M]
bool gemm_f16_nt(cublasHandle_t cublas, cudaStream_t stream, int M, int N, int K,
                 const __half* A, const __half* B, __half* C, float alpha, float beta, std::string& err) {
    HARU_CK_CUBLAS(cublasSetStream(cublas, stream), err);
    HARU_CK_CUBLAS(
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     B, CUDA_R_16F, K,
                     A, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        err);
    return true;
}

bool upload_st_f16(const SafeTensorsFile& st, const std::string& name, __half** d_ptr, size_t expected_elems,
                   size_t& vram_acc, std::string& err) {
    std::vector<uint16_t> h;
    if (!st.read_f16(name, h, err)) return false;
    if (expected_elems > 0 && h.size() != expected_elems) {
        err = "shape mismatch for " + name + ": got " + std::to_string(h.size()) + " elems, expected " +
              std::to_string(expected_elems);
        return false;
    }
    const size_t bytes = h.size() * sizeof(__half);
    HARU_CK_CUDA(cudaMalloc(d_ptr, bytes), err);
    HARU_CK_CUDA(cudaMemcpy(*d_ptr, h.data(), bytes, cudaMemcpyHostToDevice), err);
    vram_acc += bytes;
    return true;
}

bool resolve_non_lm_int8(int flag) {
    if (flag >= 0) return flag != 0;
    const char* env = std::getenv("STRATA_HARU_NON_LM_INT8");
    if (!env || !env[0]) return true;  // default ON
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0 &&
           std::strcmp(env, "OFF") != 0;
}

bool upload_st_i8_per_row(const SafeTensorsFile& st, const std::string& name, int rows, int cols,
                          int8_t** d_i8, __half** d_scale, size_t& vram_acc, std::string& err) {
    std::vector<float> h;
    if (!st.read_f32(name, h, err)) return false;
    const size_t expected = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (h.size() != expected) {
        err = "shape mismatch for " + name + ": got " + std::to_string(h.size()) + " elems, expected " +
              std::to_string(expected);
        return false;
    }
    std::vector<int8_t> w_i8(expected);
    std::vector<uint16_t> scale_f16(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        const float* src = h.data() + static_cast<size_t>(r) * cols;
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float v = std::fabs(src[c]);
            if (v > amax) amax = v;
        }
        const float s_raw = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const uint16_t s_h = f32_to_f16(s_raw);
        scale_f16[static_cast<size_t>(r)] = s_h;
        const float s_q = f16_to_f32(s_h);
        const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
        int8_t* dst = w_i8.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            float q = std::nearbyint(src[c] * inv_s);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            dst[c] = static_cast<int8_t>(q);
        }
    }
    const size_t i8_bytes = expected * sizeof(int8_t);
    const size_t sc_bytes = static_cast<size_t>(rows) * sizeof(__half);
    HARU_CK_CUDA(cudaMalloc(d_i8, i8_bytes), err);
    HARU_CK_CUDA(cudaMemcpy(*d_i8, w_i8.data(), i8_bytes, cudaMemcpyHostToDevice), err);
    HARU_CK_CUDA(cudaMalloc(d_scale, sc_bytes), err);
    HARU_CK_CUDA(cudaMemcpy(*d_scale, scale_f16.data(), sc_bytes, cudaMemcpyHostToDevice), err);
    vram_acc += i8_bytes + sc_bytes;
    return true;
}

bool upload_st_f32(const SafeTensorsFile& st, const std::string& name, float** d_ptr, size_t expected_elems,
                   size_t& vram_acc, std::string& err) {
    std::vector<float> h;
    if (!st.read_f32(name, h, err)) return false;
    if (expected_elems > 0 && h.size() != expected_elems) {
        err = "shape mismatch for " + name + ": got " + std::to_string(h.size()) + " elems, expected " +
              std::to_string(expected_elems);
        return false;
    }
    const size_t bytes = h.size() * sizeof(float);
    HARU_CK_CUDA(cudaMalloc(d_ptr, bytes), err);
    HARU_CK_CUDA(cudaMemcpy(*d_ptr, h.data(), bytes, cudaMemcpyHostToDevice), err);
    vram_acc += bytes;
    return true;
}

// ============================================================================
// CUDA Kernels (SM70..SM120 portable, pure FP16/FP32)
// ============================================================================

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// In-place add bias[N] to rows of x[B, N], then FP32 RMSNorm * norm_w[N]
__global__ void k_bias_rmsnorm_f16(__half* x, const __half* bias, const float* norm_w, int B, int N, float eps) {
    const int row = blockIdx.x;
    if (row >= B) return;
    __half* xr = x + (size_t)row * N;
    __shared__ float smem[32];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = __half2float(xr[i]) + __half2float(bias[i]);
        xr[i] = __float2half_rn(v);
        sum_sq += v * v;
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        if (lane == 0) smem[0] = rsqrtf(total / (float)N + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = __half2float(xr[i]) * inv_rms * norm_w[i];
        xr[i] = __float2half_rn(v);
    }
}

__global__ void k_add_bias_f16(__half* x, const __half* bias, int B, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * N;
    if (idx >= total) return;
    const int col = idx % N;
    x[idx] = __float2half_rn(__half2float(x[idx]) + __half2float(bias[col]));
}

// c[B, H] = silu(cond[B, H] + scalar_sum[H])
__global__ void k_cond_silu_f16(const __half* cond, const __half* scalar_sum, __half* c, int B, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    const int col = idx % H;
    float v = __half2float(cond[idx]) + __half2float(scalar_sum[col]);
    c[idx] = __float2half_rn(silu_f32(v));
}

// HeadLayer pre-FFN: h = (rms_norm(x_f32, eps) * norm_w) * (1 + scale) + shift
// where ada[B, 3H] = [shift(0..H), scale(H..2H), gate(2H..3H)]
__global__ void k_adaln_layer_f16(const float* x, const __half* norm_w, const __half* ada, __half* h,
                                  int B, int H, float eps) {
    const int row = blockIdx.x;
    if (row >= B) return;
    const float* xr = x + (size_t)row * H;
    const __half* ad = ada + (size_t)row * (3 * H);
    __half* hr = h + (size_t)row * H;
    __shared__ float smem[32];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        if (lane == 0) smem[0] = rsqrtf(total / (float)H + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float xn = xr[i] * inv_rms * __half2float(norm_w[i]);
        float shift = __half2float(ad[i]);
        float scale = __half2float(ad[H + i]);
        hr[i] = __float2half_rn(xn * (1.0f + scale) + shift);
    }
}

// FinalLayer AdaLN: h = rms_norm(x_f32, eps) * (1 + scale) + shift, ada[B, 2H]
__global__ void k_adaln_final_f16(const float* x, const __half* ada, __half* h, int B, int H, float eps) {
    const int row = blockIdx.x;
    if (row >= B) return;
    const float* xr = x + (size_t)row * H;
    const __half* ad = ada + (size_t)row * (2 * H);
    __half* hr = h + (size_t)row * H;
    __shared__ float smem[32];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        if (lane == 0) smem[0] = rsqrtf(total / (float)H + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float xn = xr[i] * inv_rms;
        float shift = __half2float(ad[i]);
        float scale = __half2float(ad[H + i]);
        hr[i] = __float2half_rn(xn * (1.0f + scale) + shift);
    }
}

// gate[i] = silu(gate[i]) * up[i]
__global__ void k_swiglu_inplace_f16(__half* gate, const __half* up, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = __half2float(gate[idx]);
    float u = __half2float(up[idx]);
    gate[idx] = __float2half_rn(silu_f32(g) * u);
}

// x_f32[r, i] += ada[r, 2H + i] * ffn_out[r, i]
__global__ void k_gated_residual_f32(float* x, const __half* ada, const __half* ffn_out, int B, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    const int row = idx / H;
    const int col = idx % H;
    float g = __half2float(ada[(size_t)row * (3 * H) + 2 * H + col]);
    x[idx] += g * __half2float(ffn_out[idx]);
}

// out_f32[i] = noise_f16[i] + h_step * vel_f16[i]
__global__ void k_flow_step_f32(const __half* noise, const __half* vel, float* out, int total, float h_step) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = __half2float(noise[idx]) + h_step * __half2float(vel[idx]);
}

__global__ void k_f32_to_f16_vec(const float* src, __half* dst, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] = __float2half_rn(src[idx]);
}

__global__ void k_f16_to_f32(const __half* src, float* dst, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    dst[idx] = __half2float(src[idx]);
}

// Fast per-row INT8 GEMV/GEMM (Y[M, N] = X[M, K] @ W_i8[N, K]^T * w_scale[N]) using __dp4a.
// Dynamically quantizes X per 128-element group in shared memory; 4 warps/block (1 warp per output row),
// 128-bit LDG.E.128 weight loads reused across BM rows of X. Requires K % 128 == 0.
template <int BM>
__global__ void k_mf_i8_gemm_f16(const int8_t* __restrict__ w_i8, const __half* __restrict__ w_scale,
                                 const __half* __restrict__ x_f16, __half* __restrict__ out_f16,
                                 int M, int N, int K) {
    extern __shared__ uint8_t smem_raw[];
    const int num_groups = K >> 7;  // K / 128
    float* s_xs = reinterpret_cast<float*>(smem_raw);
    const size_t xs_bytes = (static_cast<size_t>(BM * num_groups) * sizeof(float) + 15u) & ~size_t(15u);
    int8_t* s_xq = reinterpret_cast<int8_t*>(smem_raw + xs_bytes);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.y * BM;

    #pragma unroll
    for (int b = 0; b < BM; ++b) {
        const int m = m0 + b;
        if (m >= M) continue;
        const __half* x_row = x_f16 + static_cast<size_t>(m) * K;
        float* xs_b = s_xs + b * num_groups;
        int* xq_b = reinterpret_cast<int*>(s_xq + static_cast<size_t>(b) * K);
        for (int g = warp; g < num_groups; g += 4) {
            const int base = (g << 7) + (lane << 2);
            const __half2 h01 = *reinterpret_cast<const __half2*>(x_row + base);
            const __half2 h23 = *reinterpret_cast<const __half2*>(x_row + base + 2);
            const float f0 = __half2float(h01.x);
            const float f1 = __half2float(h01.y);
            const float f2 = __half2float(h23.x);
            const float f3 = __half2float(h23.y);
            float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) xs_b[g] = scale;
            const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s)));
            const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s)));
            const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s)));
            const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s)));
            const int packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            xq_b[(g << 5) + lane] = packed;
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int vec_n = K >> 4;  // 16 int8 per int4
    const int4* __restrict__ wv = reinterpret_cast<const int4*>(w_i8 + static_cast<size_t>(row) * K);
    float acc[BM];
    #pragma unroll
    for (int b = 0; b < BM; ++b) acc[b] = 0.0f;

    for (int v = lane; v < vec_n; v += 32) {
        const int4 wq = wv[v];
        const int g = v >> 3;
        #pragma unroll
        for (int b = 0; b < BM; ++b) {
            if (m0 + b < M) {
                const int4 xq = reinterpret_cast<const int4*>(s_xq + static_cast<size_t>(b) * K)[v];
                int idot = 0;
                idot = __dp4a(wq.x, xq.x, idot);
                idot = __dp4a(wq.y, xq.y, idot);
                idot = __dp4a(wq.z, xq.z, idot);
                idot = __dp4a(wq.w, xq.w, idot);
                acc[b] = fmaf(static_cast<float>(idot), s_xs[b * num_groups + g], acc[b]);
            }
        }
    }

    const float ws = __half2float(w_scale[row]);
    #pragma unroll
    for (int b = 0; b < BM; ++b) {
        if (m0 + b < M) {
            float s = acc[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0) {
                out_f16[static_cast<size_t>(m0 + b) * N + row] = __float2half_rn(s * ws);
            }
        }
    }
}

bool gemm_i8_nt(cudaStream_t stream, int M, int N, int K,
                const __half* A, const int8_t* B_i8, const __half* B_scale, __half* C, std::string& err) {
    if ((K & 127) != 0) {
        err = "gemm_i8_nt requires K % 128 == 0, got K=" + std::to_string(K);
        return false;
    }
    const int num_groups = K >> 7;
    const size_t xs4 = (static_cast<size_t>(4 * num_groups) * sizeof(float) + 15u) & ~size_t(15u);
    const size_t smem4 = xs4 + static_cast<size_t>(4) * K;
    if (M > 1 && smem4 <= 49152u) {
        const dim3 grid((N + 3) / 4, (M + 3) / 4);
        k_mf_i8_gemm_f16<4><<<grid, 128, smem4, stream>>>(B_i8, B_scale, A, C, M, N, K);
    } else {
        const size_t xs1 = (static_cast<size_t>(num_groups) * sizeof(float) + 15u) & ~size_t(15u);
        const size_t smem1 = xs1 + static_cast<size_t>(K);
        const dim3 grid((N + 3) / 4, M);
        k_mf_i8_gemm_f16<1><<<grid, 128, smem1, stream>>>(B_i8, B_scale, A, C, M, N, K);
    }
    return true;
}

// Fused single-kernel per-row INT8 GEMV: out[r] = scale[r] * dot(w_i8[r, :], hidden_f16[:])
// 4 warps/block (1 warp per output row), caches hidden in shared memory (12 KB for H=3072), 128-bit LDG.E.128 loads.
__global__ void k_lm_head_i8_gemv(const int8_t* __restrict__ w_i8, const float* __restrict__ scale,
                                  const __half* __restrict__ hidden_f16, float* __restrict__ out_f32,
                                  int V, int H) {
    extern __shared__ float s_h[];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        s_h[i] = __half2float(hidden_f16[i]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= V) return;

    const int vec_n = H >> 4;  // 16 int8 per int4
    const int4* __restrict__ wv = reinterpret_cast<const int4*>(w_i8 + (size_t)row * H);
    float acc = 0.0f;
    for (int v = lane; v < vec_n; v += 32) {
        const int4 q = wv[v];
        const int base = v << 4;
        const int words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = words[j];
            const int o = base + (j << 2);
            acc = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFF)), s_h[o + 0], acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFF)), s_h[o + 1], acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFF)), s_h[o + 2], acc);
            acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFF)), s_h[o + 3], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out_f32[row] = acc * scale[row];
}

// Exact FP32 dot products for preserved stream tokens (PAD / EOP / EOS)
__global__ void k_fp32_stream_dots(const __half* hidden_f16, const float* rows_f32, float* out_f32, int n_rows, int H) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float* w = rows_f32 + (size_t)row * H;
    __shared__ float smem[32];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        acc += __half2float(hidden_f16[i]) * w[i];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        if (lane == 0) out_f32[row] = total;
    }
}

void eval_scalar_embed_cpu(float value, int H, const std::vector<float>& fc1_w, const std::vector<float>& fc2_w,
                           std::vector<float>& accum) {
    constexpr int F = 256;
    constexpr int HALF = F / 2;
    float feat[F];
    const float log_10000 = std::log(10000.0f);
    for (int i = 0; i < HALF; ++i) {
        float freq = std::exp(-log_10000 * static_cast<float>(i) / static_cast<float>(HALF));
        float arg = value * freq;
        feat[i] = std::cos(arg);
        feat[HALF + i] = std::sin(arg);
    }
    std::vector<float> h(static_cast<size_t>(H), 0.0f);
    for (int r = 0; r < H; ++r) {
        const float* row = fc1_w.data() + static_cast<size_t>(r) * F;
        float s = 0.0f;
        for (int c = 0; c < F; ++c) s += row[c] * feat[c];
        h[r] = s / (1.0f + std::exp(-s));
    }
    for (int r = 0; r < H; ++r) {
        const float* row = fc2_w.data() + static_cast<size_t>(r) * H;
        float s = 0.0f;
        for (int c = 0; c < H; ++c) s += row[c] * h[c];
        accum[r] += s;
    }
}

}  // namespace

// ============================================================================
// AudioProjector
// ============================================================================

AudioProjector::~AudioProjector() { release(); }

void AudioProjector::release() {
    if (d_fc1_w_) cudaFree(d_fc1_w_);
    if (d_fc1_b_) cudaFree(d_fc1_b_);
    if (d_norm_w_) cudaFree(d_norm_w_);
    if (d_fc2_w_) cudaFree(d_fc2_w_);
    if (d_fc2_b_) cudaFree(d_fc2_b_);
    if (d_scratch_) cudaFree(d_scratch_);
    d_fc1_w_ = d_fc1_b_ = d_fc2_w_ = d_fc2_b_ = d_scratch_ = nullptr;
    d_norm_w_ = nullptr;
    scratch_cap_ = 0;
    vram_bytes_ = 0;
}

bool AudioProjector::load(const SafeTensorsFile& st, const std::string& prefix, int latent_dim, int hidden,
                          std::string& err) {
    release();
    D_ = latent_dim;
    H_ = hidden;
    if (!upload_st_f16(st, prefix + ".fc1.weight", &d_fc1_w_, (size_t)H_ * D_, vram_bytes_, err)) return false;
    if (!upload_st_f16(st, prefix + ".fc1.bias", &d_fc1_b_, (size_t)H_, vram_bytes_, err)) return false;
    if (!upload_st_f32(st, prefix + ".norm.weight", &d_norm_w_, (size_t)H_, vram_bytes_, err)) return false;
    if (!upload_st_f16(st, prefix + ".fc2.weight", &d_fc2_w_, (size_t)H_ * H_, vram_bytes_, err)) return false;
    if (!upload_st_f16(st, prefix + ".fc2.bias", &d_fc2_b_, (size_t)H_, vram_bytes_, err)) return false;
    return true;
}

bool AudioProjector::forward(cublasHandle_t cublas, cudaStream_t stream, const __half* d_in, __half* d_out, int B,
                             bool add_to_out, std::string& err) {
    if (B > scratch_cap_) {
        if (d_scratch_) cudaFree(d_scratch_);
        const size_t bytes = (size_t)B * H_ * sizeof(__half);
        HARU_CK_CUDA(cudaMalloc(&d_scratch_, bytes), err);
        scratch_cap_ = B;
    }
    if (!gemm_f16_nt(cublas, stream, B, H_, D_, d_in, d_fc1_w_, d_scratch_, 1.0f, 0.0f, err)) return false;
    k_bias_rmsnorm_f16<<<B, 256, 0, stream>>>(d_scratch_, d_fc1_b_, d_norm_w_, B, H_, 1e-6f);
    HARU_CK_CUDA(cudaGetLastError(), err);
    if (!gemm_f16_nt(cublas, stream, B, H_, H_, d_scratch_, d_fc2_w_, d_out, 1.0f, add_to_out ? 1.0f : 0.0f, err))
        return false;
    const int total = B * H_;
    k_add_bias_f16<<<(total + 255) / 256, 256, 0, stream>>>(d_out, d_fc2_b_, B, H_);
    HARU_CK_CUDA(cudaGetLastError(), err);
    return true;
}

// ============================================================================
// MeanFlowHead
// ============================================================================

MeanFlowHead::~MeanFlowHead() { release(); }

void MeanFlowHead::release() {
    if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    graph_exec_ = nullptr;
    auto free_h = [](__half*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_f = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_i8 = [](int8_t*& p) { if (p) { cudaFree(p); p = nullptr; } };
    free_h(d_latent_proj_w_);
    free_h(d_cond_proj_w_);
    for (auto& L : layers_) {
        free_h(L.norm_w);
        free_h(L.ada_w);
        free_h(L.gate_w);
        free_h(L.up_w);
        free_h(L.down_w);
        free_i8(L.gate_i8);
        free_h(L.gate_scale);
        free_i8(L.up_i8);
        free_h(L.up_scale);
        free_i8(L.down_i8);
        free_h(L.down_scale);
    }
    layers_.clear();
    free_h(d_final_ada_w_);
    free_h(d_final_proj_w_);
    free_h(d_scalar_sum_);
    free_h(d_cond_);
    free_h(d_c_);
    free_f(d_x_);
    free_h(d_ada_);
    free_h(d_h_);
    free_h(d_gate_);
    free_h(d_up_);
    free_h(d_ffn_out_);
    free_h(d_vel_);
    free_h(d_z_cur_);
    free_h(d_g_hidden_);
    free_h(d_g_noise_);
    free_f(d_g_out_);
    ws_cap_ = 0;
    vram_bytes_ = 0;
    int8_ffn_ = false;
    cached_t_ = cached_h_ = cached_guidance_ = -1.0f;
    graph_guidance_ = -1.0f;
    graph_steps_ = -1;
}

bool MeanFlowHead::load(const SafeTensorsFile& st, const HeadConfig& cfg, std::string& err, int quantize_int8) {
    release();
    cfg_ = cfg;
    H_ = cfg.hidden_size;
    D_ = cfg.latent_dim;
    FFN_ = cfg.ffn_dim();
    int8_ffn_ = resolve_non_lm_int8(quantize_int8) && ((H_ & 127) == 0) && ((FFN_ & 127) == 0);

    if (!upload_st_f16(st, "head.latent_proj.weight", &d_latent_proj_w_, (size_t)H_ * D_, vram_bytes_, err))
        return false;
    if (!upload_st_f16(st, "head.cond_proj.weight", &d_cond_proj_w_, (size_t)H_ * H_, vram_bytes_, err))
        return false;

    auto load_se = [&](const std::string& p, ScalarEmbedHost& dst) {
        return st.read_f32(p + ".fc1.weight", dst.fc1_w, err) && st.read_f32(p + ".fc2.weight", dst.fc2_w, err);
    };
    if (!load_se("head.t_embed", t_embed_) || !load_se("head.dt_embed", dt_embed_) ||
        !load_se("head.h_embed", h_embed_) || !load_se("head.omega_embed", omega_embed_))
        return false;

    layers_.resize(static_cast<size_t>(cfg.num_layers));
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string p = "head.layers." + std::to_string(i);
        auto& L = layers_[static_cast<size_t>(i)];
        if (!upload_st_f16(st, p + ".norm.weight", &L.norm_w, (size_t)H_, vram_bytes_, err)) return false;
        if (!upload_st_f16(st, p + ".ada.weight", &L.ada_w, (size_t)3 * H_ * H_, vram_bytes_, err)) return false;
        if (int8_ffn_) {
            if (!upload_st_i8_per_row(st, p + ".ffn.gate_proj.weight", FFN_, H_, &L.gate_i8, &L.gate_scale,
                                      vram_bytes_, err))
                return false;
            if (!upload_st_i8_per_row(st, p + ".ffn.up_proj.weight", FFN_, H_, &L.up_i8, &L.up_scale,
                                      vram_bytes_, err))
                return false;
            if (!upload_st_i8_per_row(st, p + ".ffn.down_proj.weight", H_, FFN_, &L.down_i8, &L.down_scale,
                                      vram_bytes_, err))
                return false;
        } else {
            if (!upload_st_f16(st, p + ".ffn.gate_proj.weight", &L.gate_w, (size_t)FFN_ * H_, vram_bytes_, err))
                return false;
            if (!upload_st_f16(st, p + ".ffn.up_proj.weight", &L.up_w, (size_t)FFN_ * H_, vram_bytes_, err))
                return false;
            if (!upload_st_f16(st, p + ".ffn.down_proj.weight", &L.down_w, (size_t)H_ * FFN_, vram_bytes_, err))
                return false;
        }
    }

    if (!upload_st_f16(st, "head.final.ada.weight", &d_final_ada_w_, (size_t)2 * H_ * H_, vram_bytes_, err))
        return false;
    if (!upload_st_f16(st, "head.final.proj.weight", &d_final_proj_w_, (size_t)D_ * H_, vram_bytes_, err))
        return false;

    HARU_CK_CUDA(cudaMalloc(&d_scalar_sum_, (size_t)H_ * sizeof(__half)), err);
    HARU_CK_CUDA(cudaMalloc(&d_g_hidden_, (size_t)H_ * sizeof(__half)), err);
    HARU_CK_CUDA(cudaMalloc(&d_g_noise_, (size_t)D_ * sizeof(__half)), err);
    HARU_CK_CUDA(cudaMalloc(&d_g_out_, (size_t)D_ * sizeof(float)), err);
    vram_bytes_ += ((size_t)2 * H_ + D_) * sizeof(__half) + (size_t)D_ * sizeof(float);
    return ensure_workspace(1, err);
}

bool MeanFlowHead::ensure_scalar_cache(float t, float h, float guidance_scale, cudaStream_t stream, std::string& err) {
    if (cached_t_ == t && cached_h_ == h && cached_guidance_ == guidance_scale) return true;
    std::vector<float> sum(static_cast<size_t>(H_), 0.0f);
    eval_scalar_embed_cpu(t, H_, t_embed_.fc1_w, t_embed_.fc2_w, sum);
    eval_scalar_embed_cpu(cfg_.interval_embed, H_, dt_embed_.fc1_w, dt_embed_.fc2_w, sum);
    eval_scalar_embed_cpu(h, H_, h_embed_.fc1_w, h_embed_.fc2_w, sum);
    eval_scalar_embed_cpu(1.0f - 1.0f / guidance_scale, H_, omega_embed_.fc1_w, omega_embed_.fc2_w, sum);
    std::vector<uint16_t> sum_f16(static_cast<size_t>(H_));
    for (int i = 0; i < H_; ++i) sum_f16[i] = f32_to_f16(sum[i]);
    HARU_CK_CUDA(cudaMemcpyAsync(d_scalar_sum_, sum_f16.data(), (size_t)H_ * sizeof(__half), cudaMemcpyHostToDevice,
                                 stream),
                 err);
    HARU_CK_CUDA(cudaStreamSynchronize(stream), err);
    cached_t_ = t;
    cached_h_ = h;
    cached_guidance_ = guidance_scale;
    return true;
}

bool MeanFlowHead::ensure_workspace(int B, std::string& err) {
    if (B <= ws_cap_) return true;
    if (graph_exec_) {
        cudaGraphExecDestroy(graph_exec_);
        graph_exec_ = nullptr;
    }
    auto realloc_h = [&](__half*& p, size_t elems) -> bool {
        if (p) cudaFree(p);
        HARU_CK_CUDA(cudaMalloc(&p, elems * sizeof(__half)), err);
        return true;
    };
    auto realloc_f = [&](float*& p, size_t elems) -> bool {
        if (p) cudaFree(p);
        HARU_CK_CUDA(cudaMalloc(&p, elems * sizeof(float)), err);
        return true;
    };
    if (!realloc_h(d_cond_, (size_t)B * H_) || !realloc_h(d_c_, (size_t)B * H_) ||
        !realloc_f(d_x_, (size_t)B * H_) || !realloc_h(d_ada_, (size_t)B * 3 * H_) ||
        !realloc_h(d_h_, (size_t)B * H_) || !realloc_h(d_gate_, (size_t)B * FFN_) ||
        !realloc_h(d_up_, (size_t)B * FFN_) || !realloc_h(d_ffn_out_, (size_t)B * H_) ||
        !realloc_h(d_vel_, (size_t)B * D_) || !realloc_h(d_z_cur_, (size_t)B * D_))
        return false;
    ws_cap_ = B;
    return true;
}

bool MeanFlowHead::run_step_body(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden,
                                 const __half* d_noise, float* d_out, int B, float h_step, std::string& err) {
    // cond = cond_proj(hidden)
    if (!gemm_f16_nt(cublas, stream, B, H_, H_, d_hidden, d_cond_proj_w_, d_cond_, 1.0f, 0.0f, err)) return false;
    // c = silu(cond + scalar_sum)
    k_cond_silu_f16<<<(B * H_ + 255) / 256, 256, 0, stream>>>(d_cond_, d_scalar_sum_, d_c_, B, H_);
    HARU_CK_CUDA(cudaGetLastError(), err);
    // x_f32 = latent_proj(noise)
    if (!gemm_f16_nt(cublas, stream, B, H_, D_, d_noise, d_latent_proj_w_, d_h_, 1.0f, 0.0f, err)) return false;
    k_f16_to_f32<<<(B * H_ + 255) / 256, 256, 0, stream>>>(d_h_, d_x_, B * H_);
    HARU_CK_CUDA(cudaGetLastError(), err);

    for (const auto& L : layers_) {
        if (!gemm_f16_nt(cublas, stream, B, 3 * H_, H_, d_c_, L.ada_w, d_ada_, 1.0f, 0.0f, err)) return false;
        k_adaln_layer_f16<<<B, 256, 0, stream>>>(d_x_, L.norm_w, d_ada_, d_h_, B, H_, cfg_.norm_eps);
        HARU_CK_CUDA(cudaGetLastError(), err);
        if (int8_ffn_) {
            if (!gemm_i8_nt(stream, B, FFN_, H_, d_h_, L.gate_i8, L.gate_scale, d_gate_, err)) return false;
            if (!gemm_i8_nt(stream, B, FFN_, H_, d_h_, L.up_i8, L.up_scale, d_up_, err)) return false;
        } else {
            if (!gemm_f16_nt(cublas, stream, B, FFN_, H_, d_h_, L.gate_w, d_gate_, 1.0f, 0.0f, err)) return false;
            if (!gemm_f16_nt(cublas, stream, B, FFN_, H_, d_h_, L.up_w, d_up_, 1.0f, 0.0f, err)) return false;
        }
        const int tot_ffn = B * FFN_;
        k_swiglu_inplace_f16<<<(tot_ffn + 255) / 256, 256, 0, stream>>>(d_gate_, d_up_, tot_ffn);
        HARU_CK_CUDA(cudaGetLastError(), err);
        if (int8_ffn_) {
            if (!gemm_i8_nt(stream, B, H_, FFN_, d_gate_, L.down_i8, L.down_scale, d_ffn_out_, err)) return false;
        } else {
            if (!gemm_f16_nt(cublas, stream, B, H_, FFN_, d_gate_, L.down_w, d_ffn_out_, 1.0f, 0.0f, err)) return false;
        }
        k_gated_residual_f32<<<(B * H_ + 255) / 256, 256, 0, stream>>>(d_x_, d_ada_, d_ffn_out_, B, H_);
        HARU_CK_CUDA(cudaGetLastError(), err);
    }

    if (!gemm_f16_nt(cublas, stream, B, 2 * H_, H_, d_c_, d_final_ada_w_, d_ada_, 1.0f, 0.0f, err)) return false;
    k_adaln_final_f16<<<B, 256, 0, stream>>>(d_x_, d_ada_, d_h_, B, H_, cfg_.norm_eps);
    HARU_CK_CUDA(cudaGetLastError(), err);
    if (!gemm_f16_nt(cublas, stream, B, D_, H_, d_h_, d_final_proj_w_, d_vel_, 1.0f, 0.0f, err)) return false;
    k_flow_step_f32<<<(B * D_ + 255) / 256, 256, 0, stream>>>(d_noise, d_vel_, d_out, B * D_, h_step);
    HARU_CK_CUDA(cudaGetLastError(), err);
    return true;
}

bool MeanFlowHead::sample(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden, const __half* d_noise,
                          float* d_out, int B, float guidance_scale, int steps, std::string& err) {
    if (steps <= 0) steps = cfg_.num_steps;
    if (guidance_scale <= 0.0f) guidance_scale = cfg_.guidance_scale;
    if (!ensure_workspace(B, err)) return false;
    const float h_step = 1.0f / static_cast<float>(steps);
    if (steps == 1) {
        if (!ensure_scalar_cache(0.0f, h_step, guidance_scale, stream, err)) return false;
        return run_step_body(cublas, stream, d_hidden, d_noise, d_out, B, h_step, err);
    }
    const int tot = B * D_;
    HARU_CK_CUDA(cudaMemcpyAsync(d_z_cur_, d_noise, (size_t)tot * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
                 err);
    for (int step = 0; step < steps; ++step) {
        const float t = static_cast<float>(step) * h_step;
        if (!ensure_scalar_cache(t, h_step, guidance_scale, stream, err)) return false;
        if (!run_step_body(cublas, stream, d_hidden, d_z_cur_, d_out, B, h_step, err)) return false;
        if (step + 1 < steps) {
            k_f32_to_f16_vec<<<(tot + 255) / 256, 256, 0, stream>>>(d_out, d_z_cur_, tot);
            HARU_CK_CUDA(cudaGetLastError(), err);
        }
    }
    return true;
}

bool MeanFlowHead::sample_t1(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden, const __half* d_noise,
                             float* d_out, float guidance_scale, int steps, std::string& err) {
    if (steps <= 0) steps = cfg_.num_steps;
    if (guidance_scale <= 0.0f) guidance_scale = cfg_.guidance_scale;
    if (steps != 1) return sample(cublas, stream, d_hidden, d_noise, d_out, 1, guidance_scale, steps, err);
    if (!ensure_workspace(1, err)) return false;
    if (!ensure_scalar_cache(0.0f, 1.0f, guidance_scale, stream, err)) return false;

    HARU_CK_CUDA(cudaMemcpyAsync(d_g_hidden_, d_hidden, (size_t)H_ * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
                 err);
    HARU_CK_CUDA(cudaMemcpyAsync(d_g_noise_, d_noise, (size_t)D_ * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
                 err);

    if (!graph_exec_ || graph_guidance_ != guidance_scale || graph_steps_ != steps) {
        if (graph_exec_) {
            cudaGraphExecDestroy(graph_exec_);
            graph_exec_ = nullptr;
        }
        // Warmup once outside capture so cuBLAS initializes handles/workspaces cleanly.
        if (!run_step_body(cublas, stream, d_g_hidden_, d_g_noise_, d_g_out_, 1, 1.0f, err)) return false;
        HARU_CK_CUDA(cudaStreamSynchronize(stream), err);

        cudaGraph_t graph = nullptr;
        HARU_CK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), err);
        bool ok = run_step_body(cublas, stream, d_g_hidden_, d_g_noise_, d_g_out_, 1, 1.0f, err);
        cudaError_t end_e = cudaStreamEndCapture(stream, &graph);
        if (!ok || end_e != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            err = ok ? std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(end_e) : err;
            return false;
        }
        cudaError_t inst_e = cudaGraphInstantiate(&graph_exec_, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (inst_e != cudaSuccess) {
            err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(inst_e);
            return false;
        }
        graph_guidance_ = guidance_scale;
        graph_steps_ = steps;
    }

    HARU_CK_CUDA(cudaGraphLaunch(graph_exec_, stream), err);
    HARU_CK_CUDA(cudaMemcpyAsync(d_out, d_g_out_, (size_t)D_ * sizeof(float), cudaMemcpyDeviceToDevice, stream), err);
    return true;
}

// ============================================================================
// TextIOHead (GGUF token_embd on CPU + output.weight on GPU)
// ============================================================================

TextIOHead::~TextIOHead() { release(); }

void TextIOHead::release() {
    if (h_embed_pin_) cudaFreeHost(h_embed_pin_);
    if (d_lm_head_f16_) cudaFree(d_lm_head_f16_);
    if (d_lm_head_i8_) cudaFree(d_lm_head_i8_);
    if (d_lm_head_scale_) cudaFree(d_lm_head_scale_);
    if (d_fp32_rows_) cudaFree(d_fp32_rows_);
    if (d_logits_f16_) cudaFree(d_logits_f16_);
    h_embed_pin_ = nullptr;
    embed_pin_cap_ = 0;
    d_lm_head_f16_ = d_logits_f16_ = nullptr;
    d_lm_head_i8_ = nullptr;
    d_lm_head_scale_ = d_fp32_rows_ = nullptr;
    embed_f16_.clear();
    fp32_ids_.clear();
    vram_bytes_ = 0;
}

namespace {
bool convert_gguf_tensor_to_f16(const strata::GgufFile& gf, const strata::TensorInfo& ti,
                                std::vector<uint16_t>& out_f16, std::string& err) {
    const size_t n = static_cast<size_t>(ti.elements());
    out_f16.resize(n);
    const uint8_t* src = gf.tensor_data(ti);
    const char* tn = ti.type_name();
    if (std::strcmp(tn, "F16") == 0) {
        std::memcpy(out_f16.data(), src, n * sizeof(uint16_t));
        return true;
    }
    if (std::strcmp(tn, "BF16") == 0) {
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out_f16[i] = f32_to_f16(bf16_to_f32(p[i]));
        return true;
    }
    if (std::strcmp(tn, "F32") == 0) {
        const auto* p = reinterpret_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) out_f16[i] = f32_to_f16(p[i]);
        return true;
    }
    err = std::string("unsupported GGUF tensor type for ") + ti.name + ": " + tn;
    return false;
}

bool read_gguf_row_f32(const strata::GgufFile& gf, const strata::TensorInfo& ti, int row, int H, float* dst,
                       std::string& err) {
    const uint8_t* src = gf.tensor_data(ti);
    const char* tn = ti.type_name();
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(H);
    if (std::strcmp(tn, "F32") == 0) {
        std::memcpy(dst, reinterpret_cast<const float*>(src) + off, (size_t)H * sizeof(float));
        return true;
    }
    if (std::strcmp(tn, "BF16") == 0) {
        const auto* p = reinterpret_cast<const uint16_t*>(src) + off;
        for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(p[i]);
        return true;
    }
    if (std::strcmp(tn, "F16") == 0) {
        const auto* p = reinterpret_cast<const uint16_t*>(src) + off;
        for (int i = 0; i < H; ++i) dst[i] = f16_to_f32(p[i]);
        return true;
    }
    err = std::string("unsupported GGUF row type: ") + tn;
    return false;
}
}  // namespace

bool TextIOHead::load_from_gguf(const std::string& gguf_path, int vocab_size, int hidden_size,
                                const std::vector<int>& fp32_row_ids, bool quantize_int8, std::string& err) {
    release();
    V_ = vocab_size;
    H_ = hidden_size;
    int8_mode_ = quantize_int8;
    fp32_ids_ = fp32_row_ids;

    std::vector<std::string> shards;
    try {
        shards = strata::gguf_split_paths(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    bool got_emb = false;
    bool got_out = false;
    std::vector<uint16_t> out_f16;
    std::vector<float> fp32_rows(fp32_ids_.size() * static_cast<size_t>(H_), 0.0f);

    for (const auto& sp : shards) {
        try {
            strata::GgufFile gf(sp);
            if (!got_emb) {
                if (const auto* ti = gf.find("token_embd.weight")) {
                    if (!convert_gguf_tensor_to_f16(gf, *ti, embed_f16_, err)) return false;
                    got_emb = true;
                }
            }
            if (!got_out) {
                if (const auto* ti = gf.find("output.weight")) {
                    for (size_t k = 0; k < fp32_ids_.size(); ++k) {
                        if (!read_gguf_row_f32(gf, *ti, fp32_ids_[k], H_, fp32_rows.data() + k * H_, err))
                            return false;
                    }
                    if (!convert_gguf_tensor_to_f16(gf, *ti, out_f16, err)) return false;
                    got_out = true;
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (got_emb && got_out) break;
    }
    if (!got_emb) {
        err = "token_embd.weight not found in GGUF";
        return false;
    }
    const size_t expected_elems = static_cast<size_t>(V_) * static_cast<size_t>(H_);
    if (embed_f16_.size() < expected_elems) {
        err = "token_embd.weight size mismatch: got " + std::to_string(embed_f16_.size()) +
              " elems, expected at least " + std::to_string(expected_elems);
        return false;
    }
    if (!got_out) {
        // Fallback to tied embeddings
        out_f16 = embed_f16_;
        for (size_t k = 0; k < fp32_ids_.size(); ++k) {
            if (fp32_ids_[k] < 0 || fp32_ids_[k] >= V_) {
                err = "fp32 stream token id out of range: " + std::to_string(fp32_ids_[k]);
                return false;
            }
            const size_t off = static_cast<size_t>(fp32_ids_[k]) * H_;
            for (int i = 0; i < H_; ++i) fp32_rows[k * H_ + i] = f16_to_f32(embed_f16_[off + i]);
        }
    } else if (out_f16.size() < expected_elems) {
        err = "output.weight size mismatch: got " + std::to_string(out_f16.size()) +
              " elems, expected at least " + std::to_string(expected_elems);
        return false;
    }

    // Slot 0 reserved for async T=1 embed_token; slots [1..1+kPrefillPinBatch) used for pinned race-free embed_tokens.
    constexpr int kPrefillPinBatch = 512;
    embed_pin_cap_ = 1 + kPrefillPinBatch;
    HARU_CK_CUDA(cudaHostAlloc(&h_embed_pin_, (size_t)embed_pin_cap_ * (size_t)H_ * sizeof(__half), cudaHostAllocDefault),
                 err);

    if (!fp32_ids_.empty()) {
        const size_t bytes = fp32_rows.size() * sizeof(float);
        HARU_CK_CUDA(cudaMalloc(&d_fp32_rows_, bytes), err);
        HARU_CK_CUDA(cudaMemcpy(d_fp32_rows_, fp32_rows.data(), bytes, cudaMemcpyHostToDevice), err);
        vram_bytes_ += bytes;
    }

    if (!int8_mode_) {
        const size_t bytes = (size_t)V_ * H_ * sizeof(__half);
        HARU_CK_CUDA(cudaMalloc(&d_lm_head_f16_, bytes), err);
        HARU_CK_CUDA(cudaMemcpy(d_lm_head_f16_, out_f16.data(), bytes, cudaMemcpyHostToDevice), err);
        vram_bytes_ += bytes;
    } else {
        std::vector<int8_t> w_i8((size_t)V_ * H_);
        std::vector<float> scale((size_t)V_);
        for (int r = 0; r < V_; ++r) {
            const uint16_t* src = out_f16.data() + (size_t)r * H_;
            float amax = 0.0f;
            for (int c = 0; c < H_; ++c) {
                float v = std::fabs(f16_to_f32(src[c]));
                if (v > amax) amax = v;
            }
            const float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv_s = 1.0f / s;
            scale[r] = s;
            int8_t* dst = w_i8.data() + (size_t)r * H_;
            for (int c = 0; c < H_; ++c) {
                float q = std::nearbyint(f16_to_f32(src[c]) * inv_s);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                dst[c] = static_cast<int8_t>(q);
            }
        }
        HARU_CK_CUDA(cudaMalloc(&d_lm_head_i8_, (size_t)V_ * H_), err);
        HARU_CK_CUDA(cudaMemcpy(d_lm_head_i8_, w_i8.data(), (size_t)V_ * H_, cudaMemcpyHostToDevice), err);
        HARU_CK_CUDA(cudaMalloc(&d_lm_head_scale_, (size_t)V_ * sizeof(float)), err);
        HARU_CK_CUDA(cudaMemcpy(d_lm_head_scale_, scale.data(), (size_t)V_ * sizeof(float), cudaMemcpyHostToDevice), err);
        vram_bytes_ += (size_t)V_ * H_ + (size_t)V_ * sizeof(float);
    }

    if (!int8_mode_) {
        HARU_CK_CUDA(cudaMalloc(&d_logits_f16_, (size_t)V_ * sizeof(__half)), err);
        vram_bytes_ += (size_t)V_ * sizeof(__half);
    }
    return true;
}

bool TextIOHead::embed_token(int token_id, __half* d_out_f16, cudaStream_t stream, std::string& err) {
    if (token_id < 0 || token_id >= V_) {
        err = "token_id out of range: " + std::to_string(token_id);
        return false;
    }
    std::memcpy(h_embed_pin_, embed_f16_.data() + (size_t)token_id * H_, (size_t)H_ * sizeof(__half));
    HARU_CK_CUDA(cudaMemcpyAsync(d_out_f16, h_embed_pin_, (size_t)H_ * sizeof(__half), cudaMemcpyHostToDevice, stream),
                 err);
    return true;
}

bool TextIOHead::embed_tokens(const int* token_ids, int count, __half* d_out_f16, cudaStream_t stream,
                              std::string& err) {
    if (count <= 0) return true;
    const int stage_cap = std::max(1, embed_pin_cap_ - 1);
    __half* stage_base = h_embed_pin_ + (embed_pin_cap_ > 1 ? H_ : 0);
    for (int off = 0; off < count; off += stage_cap) {
        const int chunk = std::min(stage_cap, count - off);
        for (int i = 0; i < chunk; ++i) {
            const int tid = token_ids[off + i];
            if (tid < 0 || tid >= V_) {
                err = "token_id out of range: " + std::to_string(tid);
                return false;
            }
            std::memcpy(stage_base + (size_t)i * H_, embed_f16_.data() + (size_t)tid * H_,
                        (size_t)H_ * sizeof(uint16_t));
        }
        HARU_CK_CUDA(cudaMemcpyAsync(d_out_f16 + (size_t)off * H_, stage_base,
                                     (size_t)chunk * (size_t)H_ * sizeof(__half), cudaMemcpyHostToDevice, stream),
                     err);
        // Ensure DMA from pinned staging finishes before stage_base can be reused on next sub-chunk or caller loop.
        HARU_CK_CUDA(cudaStreamSynchronize(stream), err);
    }
    return true;
}

bool TextIOHead::compute_logits(cublasHandle_t cublas, cudaStream_t stream, const __half* d_hidden_f16,
                                float* d_logits_f32, std::string& err) {
    if (!int8_mode_) {
        if (!gemm_f16_nt(cublas, stream, 1, V_, H_, d_hidden_f16, d_lm_head_f16_, d_logits_f16_, 1.0f, 0.0f, err))
            return false;
        k_f16_to_f32<<<(V_ + 255) / 256, 256, 0, stream>>>(d_logits_f16_, d_logits_f32, V_);
        HARU_CK_CUDA(cudaGetLastError(), err);
        return true;
    }
    const int grid = (V_ + 3) / 4;
    const size_t smem = static_cast<size_t>(H_) * sizeof(float);
    k_lm_head_i8_gemv<<<grid, 128, smem, stream>>>(d_lm_head_i8_, d_lm_head_scale_, d_hidden_f16, d_logits_f32, V_, H_);
    HARU_CK_CUDA(cudaGetLastError(), err);
    return true;
}

bool TextIOHead::compute_fp32_stream_logits(cudaStream_t stream, const __half* d_hidden_f16, float* d_out_f32,
                                            std::string& err) {
    if (fp32_ids_.empty()) return true;
    k_fp32_stream_dots<<<(int)fp32_ids_.size(), 256, 0, stream>>>(d_hidden_f16, d_fp32_rows_, d_out_f32,
                                                                  (int)fp32_ids_.size(), H_);
    HARU_CK_CUDA(cudaGetLastError(), err);
    return true;
}

}  // namespace strata::haru

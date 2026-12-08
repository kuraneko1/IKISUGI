// src/haru/vibevoice_codec.cu - Pure C++/CUDA VibeVoice causal acoustic codec (zero PyTorch, zero cuDNN).
#include "strata/haru/vibevoice_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::haru {

namespace {

#define VC_CK_CUDA(expr, err_str)                                                                      \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            (err_str) = std::string(#expr) + " failed: " + cudaGetErrorString(_e);                     \
            return false;                                                                              \
        }                                                                                              \
    } while (0)

#define VC_CK_CUBLAS(expr, err_str)                                                                    \
    do {                                                                                               \
        cublasStatus_t _s = (expr);                                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                             \
            (err_str) = std::string(#expr) + " failed: cublas status " + std::to_string((int)_s);      \
            return false;                                                                              \
        }                                                                                              \
    } while (0)

bool gemm_f16_nt(cublasHandle_t cublas, cudaStream_t stream, int M, int N, int K,
                 const __half* A, const __half* B, __half* C, float alpha, float beta, std::string& err) {
    VC_CK_CUBLAS(cublasSetStream(cublas, stream), err);
    VC_CK_CUBLAS(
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

bool upload_vec_f16(const std::vector<uint16_t>& h, __half** d_ptr, size_t& vram_acc, std::string& err) {
    const size_t bytes = h.size() * sizeof(__half);
    VC_CK_CUDA(cudaMalloc(d_ptr, bytes), err);
    VC_CK_CUDA(cudaMemcpy(*d_ptr, h.data(), bytes, cudaMemcpyHostToDevice), err);
    vram_acc += bytes;
    return true;
}

bool upload_st_f16(const SafeTensorsFile& st, const std::string& name, __half** d_ptr, size_t& vram_acc,
                   std::string& err) {
    std::vector<uint16_t> h;
    if (!st.read_f16(name, h, err)) return false;
    return upload_vec_f16(h, d_ptr, vram_acc, err);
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
    VC_CK_CUDA(cudaMalloc(d_i8, i8_bytes), err);
    VC_CK_CUDA(cudaMemcpy(*d_i8, w_i8.data(), i8_bytes, cudaMemcpyHostToDevice), err);
    VC_CK_CUDA(cudaMalloc(d_scale, sc_bytes), err);
    VC_CK_CUDA(cudaMemcpy(*d_scale, scale_f16.data(), sc_bytes, cudaMemcpyHostToDevice), err);
    vram_acc += i8_bytes + sc_bytes;
    return true;
}

bool upload_st_f32(const SafeTensorsFile& st, const std::string& name, float** d_ptr, size_t& vram_acc,
                   std::string& err) {
    std::vector<float> h;
    if (!st.read_f32(name, h, err)) return false;
    const size_t bytes = h.size() * sizeof(float);
    VC_CK_CUDA(cudaMalloc(d_ptr, bytes), err);
    VC_CK_CUDA(cudaMemcpy(*d_ptr, h.data(), bytes, cudaMemcpyHostToDevice), err);
    vram_acc += bytes;
    return true;
}

// ============================================================================
// CUDA Kernels
// ============================================================================

__global__ void k_f32_to_f16(const float* src, __half* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_f16_to_f32_vc(const __half* src, float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// RMSNorm over last dim C for [T, C] row-major
__global__ void k_rmsnorm_tc_f16(const __half* x, const float* w, __half* out, int T, int C, float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const __half* xr = x + (size_t)t * C;
    __half* yr = out + (size_t)t * C;
    __shared__ float smem[32];
    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = __half2float(xr[c]);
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
        if (lane == 0) smem[0] = rsqrtf(total / (float)C + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        yr[c] = __float2half_rn(__half2float(xr[c]) * inv_rms * w[c]);
    }
}

// Build im2col [T_out, K * C_in] from state[ctx, C_in] + x[T_in, C_in] (with zero-pad if tail > 0)
__global__ void k_im2col_causal_f16(const __half* state, const __half* x, __half* im2col,
                                    int T_in, int T_out, int C_in, int K, int S, int ctx) {
    const int col_w = K * C_in;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T_out * col_w;
    if (idx >= total) return;
    const int t_out = idx / col_w;
    const int rem = idx - t_out * col_w;
    const int k = rem / C_in;
    const int c = rem - k * C_in;
    const int pos = t_out * S + k;  // index in [state(0..ctx-1), x(0..T_in-1), zero-pad]
    __half v = __float2half_rn(0.0f);
    if (pos < ctx) {
        v = state[(size_t)pos * C_in + c];
    } else {
        const int xi = pos - ctx;
        if (xi < T_in) v = x[(size_t)xi * C_in + c];
    }
    im2col[idx] = v;
}

// Copy last `ctx` rows of [state(ctx); x(T_pad)] into tmp_state[ctx, C_in]
__global__ void k_update_state_causal_f16(const __half* state, const __half* x, __half* dst_state,
                                          int T_in, int T_pad, int C_in, int ctx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = ctx * C_in;
    if (idx >= total) return;
    const int r = idx / C_in;
    const int c = idx - r * C_in;
    const int cat_len = ctx + T_pad;
    const int pos = cat_len - ctx + r;  // = T_pad + r
    __half v = __float2half_rn(0.0f);
    if (pos < ctx) {
        v = state[(size_t)pos * C_in + c];
    } else {
        const int xi = pos - ctx;
        if (xi < T_in) v = x[(size_t)xi * C_in + c];
    }
    dst_state[idx] = v;
}

__global__ void k_add_bias_tc_f16(__half* x, const __half* bias, int T, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    const int c = idx % C;
    x[idx] = __float2half_rn(__half2float(x[idx]) + __half2float(bias[c]));
}

// Overlap-add + bias for CausalConvTranspose1d:
// raw has shape [T_in, 2*S, C_out], state has [S, C_out], out has [T_in * S, C_out]
__global__ void k_convt_overlap_add_f16(const __half* raw, const __half* state, const __half* bias,
                                        __half* out, __half* next_state, int T_in, int S, int C_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T_in * S * C_out;
    if (idx < total) {
        const int row = idx / C_out;
        const int c = idx - row * C_out;
        const int t = row / S;
        const int r = row - t * S;
        const float cur = __half2float(raw[((size_t)t * (2 * S) + r) * C_out + c]);
        const float prev = (t == 0)
                               ? __half2float(state[(size_t)r * C_out + c])
                               : __half2float(raw[((size_t)(t - 1) * (2 * S) + (S + r)) * C_out + c]);
        out[idx] = __float2half_rn(cur + prev + __half2float(bias[c]));
    }
    if (idx < S * C_out) {
        const int r = idx / C_out;
        const int c = idx - r * C_out;
        next_state[idx] = raw[((size_t)(T_in - 1) * (2 * S) + (S + r)) * C_out + c];
    }
}

// Fused depthwise CausalConv1d(K=7, S=1, ctx=6) + bias + *gamma + residual add into x[T, C]
__global__ void k_dw_conv7_residual_f16(const __half* state, const __half* x_norm, const __half* dw_w,
                                        const __half* dw_b, const __half* gamma, __half* x_io, int T, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    const int t = idx / C;
    const int c = idx - t * C;
    float acc = __half2float(dw_b[c]);
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        const int pos = t + k;
        const float xv = (pos < 6) ? __half2float(state[(size_t)pos * C + c])
                                   : __half2float(x_norm[(size_t)(pos - 6) * C + c]);
        acc += xv * __half2float(dw_w[(size_t)k * C + c]);
    }
    x_io[idx] = __float2half_rn(__half2float(x_io[idx]) + acc * __half2float(gamma[c]));
}

// Fused bias + exact GELU (matches PyTorch F.gelu)
__global__ void k_bias_gelu_f16(__half* x, const __half* bias, int T, int C4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C4) return;
    const int c = idx % C4;
    const float v = __half2float(x[idx]) + __half2float(bias[c]);
    const float y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2half_rn(y);
}

// Fused (h + bias) * ffn_gamma + residual x
__global__ void k_bias_gamma_res_f16(__half* x_io, const __half* h, const __half* bias, const __half* gamma,
                                     int T, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    const int c = idx % C;
    const float hv = __half2float(h[idx]) + __half2float(bias[c]);
    x_io[idx] = __float2half_rn(__half2float(x_io[idx]) + hv * __half2float(gamma[c]));
}

// Fast per-row INT8 GEMV/GEMM (Y[M, N] = X[M, K] @ W_i8[N, K]^T * w_scale[N]) using __dp4a.
// Dynamically quantizes X per 128-element group in shared memory; 4 warps/block (1 warp per output row),
// 128-bit LDG.E.128 weight loads reused across BM rows of X. Requires K % 128 == 0.
template <int BM>
__global__ void k_vc_i8_gemm_f16(const int8_t* __restrict__ w_i8, const __half* __restrict__ w_scale,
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
        k_vc_i8_gemm_f16<4><<<grid, 128, smem4, stream>>>(B_i8, B_scale, A, C, M, N, K);
    } else {
        const size_t xs1 = (static_cast<size_t>(num_groups) * sizeof(float) + 15u) & ~size_t(15u);
        const size_t smem1 = xs1 + static_cast<size_t>(K);
        const dim3 grid((N + 3) / 4, M);
        k_vc_i8_gemm_f16<1><<<grid, 128, smem1, stream>>>(B_i8, B_scale, A, C, M, N, K);
    }
    return true;
}

}  // namespace

// ============================================================================
// VibeVoiceCodec lifecycle & loading
// ============================================================================

VibeVoiceCodec::~VibeVoiceCodec() { release(); }

void VibeVoiceCodec::release() {
    if (enc_graph_) cudaGraphExecDestroy(enc_graph_);
    if (dec_graph_) cudaGraphExecDestroy(dec_graph_);
    enc_graph_ = dec_graph_ = nullptr;

    auto free_h = [](__half*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_f = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_i8 = [](int8_t*& p) { if (p) { cudaFree(p); p = nullptr; } };

    auto free_c1 = [&](Conv1dLayer& L) { free_h(L.w_mat); free_h(L.bias); free_h(L.state); };
    auto free_ct = [&](ConvT1dLayer& L) { free_h(L.w_mat); free_h(L.bias); free_h(L.state); };
    auto free_blk = [&](BlockLayer& B) {
        free_f(B.norm_w); free_h(B.dw_w); free_h(B.dw_b); free_h(B.gamma);
        free_f(B.ffn_norm_w); free_h(B.fc1_w); free_i8(B.fc1_i8); free_h(B.fc1_scale); free_h(B.fc1_b);
        free_h(B.fc2_w); free_i8(B.fc2_i8); free_h(B.fc2_scale); free_h(B.fc2_b); free_h(B.ffn_gamma); free_h(B.state);
        B.ffn_int8 = false;
    };

    free_c1(enc_stem_);
    for (auto& L : enc_down_) free_c1(L);
    enc_down_.clear();
    for (auto& stg : enc_stages_) for (auto& B : stg) free_blk(B);
    enc_stages_.clear();
    free_c1(enc_head_);

    free_c1(dec_stem_);
    for (auto& L : dec_up_) free_ct(L);
    dec_up_.clear();
    for (auto& stg : dec_stages_) for (auto& B : stg) free_blk(B);
    dec_stages_.clear();
    free_c1(dec_head_);

    free_h(d_buf_a_); free_h(d_buf_b_); free_h(d_norm_);
    free_h(d_im2col_); free_h(d_ffn_); free_h(d_state_tmp_);
    free_f(d_g_enc_in_); free_f(d_g_enc_out_); free_f(d_g_dec_in_); free_f(d_g_dec_out_);
    ws_max_frames_ = 0;
    ws_buf_elems_ = 0;
    vram_bytes_ = 0;
    int8_ffn_ = false;
}

bool VibeVoiceCodec::load(const SafeTensorsFile& st, const CodecConfig& cfg, std::string& err, int quantize_int8) {
    release();
    cfg_ = cfg;
    int8_ffn_ = resolve_non_lm_int8(quantize_int8);
    frame_samples_ = 1;
    for (int r : cfg.ratios) frame_samples_ *= r;

    // Optional latent_scale / latent_bias scalars in codec.safetensors
    if (st.find("latent_scale")) {
        std::vector<float> tmp;
        if (!st.read_f32("latent_scale", tmp, err)) return false;
        if (!tmp.empty()) latent_scale_ = tmp[0];
    }
    if (st.find("latent_bias")) {
        std::vector<float> tmp;
        if (!st.read_f32("latent_bias", tmp, err)) return false;
        if (!tmp.empty()) latent_bias_ = tmp[0];
    }

    auto load_conv1d = [&](const std::string& p, int c_in, int c_out, int K, int S, Conv1dLayer& L) -> bool {
        L.c_in = c_in;
        L.c_out = c_out;
        L.kernel = K;
        L.stride = S;
        L.context = K - S;
        std::vector<uint16_t> w_raw;
        if (!st.read_f16(p + ".weight", w_raw, err)) return false;
        // PyTorch [c_out, c_in, K] -> [c_out, K * c_in]
        std::vector<uint16_t> w_t((size_t)c_out * K * c_in);
        for (int o = 0; o < c_out; ++o) {
            for (int ci = 0; ci < c_in; ++ci) {
                for (int k = 0; k < K; ++k) {
                    w_t[((size_t)o * K + k) * c_in + ci] = w_raw[((size_t)o * c_in + ci) * K + k];
                }
            }
        }
        if (!upload_vec_f16(w_t, &L.w_mat, vram_bytes_, err)) return false;
        if (!upload_st_f16(st, p + ".bias", &L.bias, vram_bytes_, err)) return false;
        const size_t sb = (size_t)L.context * c_in * sizeof(__half);
        VC_CK_CUDA(cudaMalloc(&L.state, sb), err);
        VC_CK_CUDA(cudaMemset(L.state, 0, sb), err);
        vram_bytes_ += sb;
        return true;
    };

    auto load_convt1d = [&](const std::string& p, int c_in, int c_out, int S, ConvT1dLayer& L) -> bool {
        L.c_in = c_in;
        L.c_out = c_out;
        L.stride = S;
        const int K = 2 * S;
        std::vector<uint16_t> w_raw;
        if (!st.read_f16(p + ".weight", w_raw, err)) return false;
        // PyTorch [c_in, c_out, 2*S] -> [2*S * c_out, c_in]
        std::vector<uint16_t> w_t((size_t)K * c_out * c_in);
        for (int ci = 0; ci < c_in; ++ci) {
            for (int co = 0; co < c_out; ++co) {
                for (int k = 0; k < K; ++k) {
                    w_t[((size_t)k * c_out + co) * c_in + ci] = w_raw[((size_t)ci * c_out + co) * K + k];
                }
            }
        }
        if (!upload_vec_f16(w_t, &L.w_mat, vram_bytes_, err)) return false;
        if (!upload_st_f16(st, p + ".bias", &L.bias, vram_bytes_, err)) return false;
        const size_t sb = (size_t)S * c_out * sizeof(__half);
        VC_CK_CUDA(cudaMalloc(&L.state, sb), err);
        VC_CK_CUDA(cudaMemset(L.state, 0, sb), err);
        vram_bytes_ += sb;
        return true;
    };

    auto load_block = [&](const std::string& p, int dim, bool use_int8, BlockLayer& B) -> bool {
        B.dim = dim;
        B.ffn_int8 = use_int8 && ((dim & 127) == 0);
        if (!upload_st_f32(st, p + ".norm.weight", &B.norm_w, vram_bytes_, err)) return false;
        std::vector<uint16_t> dw_raw;
        if (!st.read_f16(p + ".conv.weight", dw_raw, err)) return false;
        // [dim, 1, 7] -> [7, dim]
        std::vector<uint16_t> dw_t((size_t)7 * dim);
        for (int c = 0; c < dim; ++c) {
            for (int k = 0; k < 7; ++k) dw_t[(size_t)k * dim + c] = dw_raw[(size_t)c * 7 + k];
        }
        if (!upload_vec_f16(dw_t, &B.dw_w, vram_bytes_, err)) return false;
        if (!upload_st_f16(st, p + ".conv.bias", &B.dw_b, vram_bytes_, err)) return false;
        if (!upload_st_f16(st, p + ".gamma", &B.gamma, vram_bytes_, err)) return false;
        if (!upload_st_f32(st, p + ".ffn_norm.weight", &B.ffn_norm_w, vram_bytes_, err)) return false;
        if (B.ffn_int8) {
            if (!upload_st_i8_per_row(st, p + ".fc1.weight", 4 * dim, dim, &B.fc1_i8, &B.fc1_scale, vram_bytes_, err))
                return false;
        } else {
            if (!upload_st_f16(st, p + ".fc1.weight", &B.fc1_w, vram_bytes_, err)) return false;
        }
        if (!upload_st_f16(st, p + ".fc1.bias", &B.fc1_b, vram_bytes_, err)) return false;
        if (B.ffn_int8) {
            if (!upload_st_i8_per_row(st, p + ".fc2.weight", dim, 4 * dim, &B.fc2_i8, &B.fc2_scale, vram_bytes_, err))
                return false;
        } else {
            if (!upload_st_f16(st, p + ".fc2.weight", &B.fc2_w, vram_bytes_, err)) return false;
        }
        if (!upload_st_f16(st, p + ".fc2.bias", &B.fc2_b, vram_bytes_, err)) return false;
        if (!upload_st_f16(st, p + ".ffn_gamma", &B.ffn_gamma, vram_bytes_, err)) return false;
        const size_t sb = (size_t)6 * dim * sizeof(__half);
        VC_CK_CUDA(cudaMalloc(&B.state, sb), err);
        VC_CK_CUDA(cudaMemset(B.state, 0, sb), err);
        vram_bytes_ += sb;
        return true;
    };

    const int c0 = cfg.base_channels;
    const int n_rat = static_cast<int>(cfg.ratios.size());

    // Encoder: strides = reversed(ratios)
    if (!load_conv1d("codec.encoder.stem", 1, c0, 7, 1, enc_stem_)) return false;
    enc_down_.resize(static_cast<size_t>(n_rat));
    for (int i = 0; i < n_rat; ++i) {
        const int s = cfg.ratios[static_cast<size_t>(n_rat - 1 - i)];
        if (!load_conv1d("codec.encoder.down." + std::to_string(i), c0 << i, c0 << (i + 1), 2 * s, s, enc_down_[i]))
            return false;
    }
    enc_stages_.resize(cfg.encoder_depths.size());
    for (size_t i = 0; i < cfg.encoder_depths.size(); ++i) {
        enc_stages_[i].resize(static_cast<size_t>(cfg.encoder_depths[i]));
        // Stage 5-6 (C=1024, 2048): optional per-row INT8 FFN; Stage 0-4 stay FP16
        const bool use_i8 = int8_ffn_ && (i >= 5);
        for (int j = 0; j < cfg.encoder_depths[i]; ++j) {
            const std::string p = "codec.encoder.stages." + std::to_string(i) + "." + std::to_string(j);
            if (!load_block(p, c0 << i, use_i8, enc_stages_[i][j])) return false;
        }
    }
    if (!load_conv1d("codec.encoder.head", c0 << n_rat, cfg.latent_dim, 7, 1, enc_head_)) return false;

    // Decoder: strides = ratios
    if (!load_conv1d("codec.decoder.stem", cfg.latent_dim, c0 << n_rat, 7, 1, dec_stem_)) return false;
    dec_up_.resize(static_cast<size_t>(n_rat));
    for (int i = 0; i < n_rat; ++i) {
        const int s = cfg.ratios[static_cast<size_t>(i)];
        if (!load_convt1d("codec.decoder.up." + std::to_string(i), c0 << (n_rat - i), c0 << (n_rat - i - 1), s,
                          dec_up_[i]))
            return false;
    }
    dec_stages_.resize(cfg.decoder_depths.size());
    for (size_t i = 0; i < cfg.decoder_depths.size(); ++i) {
        dec_stages_[i].resize(static_cast<size_t>(cfg.decoder_depths[i]));
        const int scale_idx = n_rat - static_cast<int>(i);
        // Mirror of Stage 5-6 (decoder stages 0-1, C=2048, 1024): optional per-row INT8 FFN; Stage 0-4 stay FP16
        const bool use_i8 = int8_ffn_ && (scale_idx >= 5);
        for (int j = 0; j < cfg.decoder_depths[i]; ++j) {
            const std::string p = "codec.decoder.stages." + std::to_string(i) + "." + std::to_string(j);
            if (!load_block(p, c0 << scale_idx, use_i8, dec_stages_[i][j])) return false;
        }
    }
    if (!load_conv1d("codec.decoder.head", c0, 1, 7, 1, dec_head_)) return false;

    // Static I/O buffers for T=1 CUDA Graphs
    VC_CK_CUDA(cudaMalloc(&d_g_enc_in_, (size_t)frame_samples_ * sizeof(float)), err);
    VC_CK_CUDA(cudaMalloc(&d_g_enc_out_, (size_t)cfg.latent_dim * sizeof(float)), err);
    VC_CK_CUDA(cudaMalloc(&d_g_dec_in_, (size_t)cfg.latent_dim * sizeof(float)), err);
    VC_CK_CUDA(cudaMalloc(&d_g_dec_out_, (size_t)frame_samples_ * sizeof(float)), err);
    vram_bytes_ += (size_t)(2 * frame_samples_ + 2 * cfg.latent_dim) * sizeof(float);

    return ensure_workspace(1, err);
}

bool VibeVoiceCodec::reset_encoder_state(cudaStream_t stream, std::string& err) {
    auto z_c1 = [&](Conv1dLayer& L) -> bool {
        VC_CK_CUDA(cudaMemsetAsync(L.state, 0, (size_t)L.context * L.c_in * sizeof(__half), stream), err);
        return true;
    };
    if (!z_c1(enc_stem_)) return false;
    for (auto& L : enc_down_) if (!z_c1(L)) return false;
    for (auto& stg : enc_stages_)
        for (auto& B : stg)
            VC_CK_CUDA(cudaMemsetAsync(B.state, 0, (size_t)6 * B.dim * sizeof(__half), stream), err);
    return z_c1(enc_head_);
}

bool VibeVoiceCodec::reset_decoder_state(cudaStream_t stream, std::string& err) {
    VC_CK_CUDA(cudaMemsetAsync(dec_stem_.state, 0, (size_t)dec_stem_.context * dec_stem_.c_in * sizeof(__half), stream),
               err);
    for (auto& L : dec_up_)
        VC_CK_CUDA(cudaMemsetAsync(L.state, 0, (size_t)L.stride * L.c_out * sizeof(__half), stream), err);
    for (auto& stg : dec_stages_)
        for (auto& B : stg)
            VC_CK_CUDA(cudaMemsetAsync(B.state, 0, (size_t)6 * B.dim * sizeof(__half), stream), err);
    VC_CK_CUDA(cudaMemsetAsync(dec_head_.state, 0, (size_t)dec_head_.context * dec_head_.c_in * sizeof(__half), stream),
               err);
    return true;
}

bool VibeVoiceCodec::reset_states(cudaStream_t stream, std::string& err) {
    return reset_encoder_state(stream, err) && reset_decoder_state(stream, err);
}

bool VibeVoiceCodec::ensure_workspace(int max_frames, std::string& err) {
    if (max_frames <= ws_max_frames_) return true;
    // Reallocating workspace invalidates any captured T=1 graphs referencing old buffer addresses.
    if (enc_graph_) { cudaGraphExecDestroy(enc_graph_); enc_graph_ = nullptr; }
    if (dec_graph_) { cudaGraphExecDestroy(dec_graph_); dec_graph_ = nullptr; }
    // Per-frame peak elements:
    // - feature map [T, C]: frame_samples * base_channels (3200 * 32 = 102,400)
    // - FFN [T, 4C]: 4 * 102,400 = 409,600
    // - im2col / convT_raw: max(frame_samples * 7 * base_channels = 716,800)
    const size_t feat_elems = (size_t)max_frames * (size_t)frame_samples_ * (size_t)cfg_.base_channels;
    const size_t ffn_elems = feat_elems * 4;
    const size_t im2col_elems = feat_elems * 8;  // safely covers K=7 * base_channels and all down/up stages
    const size_t max_state_elems = (size_t)16 * (size_t)(cfg_.base_channels << cfg_.ratios.size());

    auto realloc_h = [&](__half*& p, size_t elems) -> bool {
        if (p) cudaFree(p);
        VC_CK_CUDA(cudaMalloc(&p, elems * sizeof(__half)), err);
        return true;
    };
    if (!realloc_h(d_buf_a_, feat_elems) || !realloc_h(d_buf_b_, feat_elems) || !realloc_h(d_norm_, feat_elems) ||
        !realloc_h(d_ffn_, ffn_elems) || !realloc_h(d_im2col_, im2col_elems) ||
        !realloc_h(d_state_tmp_, max_state_elems))
        return false;
    ws_max_frames_ = max_frames;
    ws_buf_elems_ = feat_elems;
    return true;
}

// ============================================================================
// Layer execution
// ============================================================================

bool VibeVoiceCodec::run_conv1d(cublasHandle_t cublas, cudaStream_t stream, Conv1dLayer& L, const __half* d_in,
                                int T_in, __half* d_out, int& T_out, std::string& err) {
    const int tail = T_in % L.stride;
    const int T_pad = tail ? (T_in + L.stride - tail) : T_in;
    T_out = T_pad / L.stride;
    const int col_w = L.kernel * L.c_in;
    const int tot_im2col = T_out * col_w;
    k_im2col_causal_f16<<<(tot_im2col + 255) / 256, 256, 0, stream>>>(L.state, d_in, d_im2col_, T_in, T_out, L.c_in,
                                                                      L.kernel, L.stride, L.context);
    // Update state via tmp buffer (safe when T_pad < context)
    const int tot_st = L.context * L.c_in;
    k_update_state_causal_f16<<<(tot_st + 255) / 256, 256, 0, stream>>>(L.state, d_in, d_state_tmp_, T_in, T_pad,
                                                                        L.c_in, L.context);
    VC_CK_CUDA(cudaMemcpyAsync(L.state, d_state_tmp_, (size_t)tot_st * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
               err);

    if (!gemm_f16_nt(cublas, stream, T_out, L.c_out, col_w, d_im2col_, L.w_mat, d_out, 1.0f, 0.0f, err)) return false;
    const int tot_out = T_out * L.c_out;
    k_add_bias_tc_f16<<<(tot_out + 255) / 256, 256, 0, stream>>>(d_out, L.bias, T_out, L.c_out);
    return true;
}

bool VibeVoiceCodec::run_convt1d(cublasHandle_t cublas, cudaStream_t stream, ConvT1dLayer& L, const __half* d_in,
                                 int T_in, __half* d_out, int& T_out, std::string& err) {
    T_out = T_in * L.stride;
    const int N_raw = 2 * L.stride * L.c_out;
    if (!gemm_f16_nt(cublas, stream, T_in, N_raw, L.c_in, d_in, L.w_mat, d_im2col_, 1.0f, 0.0f, err)) return false;
    const int tot_out = T_out * L.c_out;
    const int tot_st = L.stride * L.c_out;
    const int launch = std::max(tot_out, tot_st);
    k_convt_overlap_add_f16<<<(launch + 255) / 256, 256, 0, stream>>>(d_im2col_, L.state, L.bias, d_out, d_state_tmp_,
                                                                      T_in, L.stride, L.c_out);
    VC_CK_CUDA(cudaMemcpyAsync(L.state, d_state_tmp_, (size_t)tot_st * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
               err);
    return true;
}

bool VibeVoiceCodec::run_block(cublasHandle_t cublas, cudaStream_t stream, BlockLayer& B, __half* d_x, int T,
                               std::string& err) {
    const int C = B.dim;
    const int C4 = 4 * C;
    const int threads = (C >= 256) ? 256 : ((C >= 128) ? 128 : 64);

    // 1) Depthwise causal conv branch: x += gamma * conv(rmsnorm(x))
    k_rmsnorm_tc_f16<<<T, threads, 0, stream>>>(d_x, B.norm_w, d_norm_, T, C, cfg_.norm_eps);
    const int tot_tc = T * C;
    k_dw_conv7_residual_f16<<<(tot_tc + 255) / 256, 256, 0, stream>>>(B.state, d_norm_, B.dw_w, B.dw_b, B.gamma, d_x, T,
                                                                      C);
    const int tot_st = 6 * C;
    k_update_state_causal_f16<<<(tot_st + 255) / 256, 256, 0, stream>>>(B.state, d_norm_, d_state_tmp_, T, T, C, 6);
    VC_CK_CUDA(cudaMemcpyAsync(B.state, d_state_tmp_, (size_t)tot_st * sizeof(__half), cudaMemcpyDeviceToDevice, stream),
               err);

    // 2) FFN branch: x += ffn_gamma * fc2(gelu(fc1(rmsnorm(x))))
    k_rmsnorm_tc_f16<<<T, threads, 0, stream>>>(d_x, B.ffn_norm_w, d_norm_, T, C, cfg_.norm_eps);
    if (B.ffn_int8) {
        if (!gemm_i8_nt(stream, T, C4, C, d_norm_, B.fc1_i8, B.fc1_scale, d_ffn_, err)) return false;
    } else {
        if (!gemm_f16_nt(cublas, stream, T, C4, C, d_norm_, B.fc1_w, d_ffn_, 1.0f, 0.0f, err)) return false;
    }
    const int tot_4c = T * C4;
    k_bias_gelu_f16<<<(tot_4c + 255) / 256, 256, 0, stream>>>(d_ffn_, B.fc1_b, T, C4);
    if (B.ffn_int8) {
        if (!gemm_i8_nt(stream, T, C, C4, d_ffn_, B.fc2_i8, B.fc2_scale, d_norm_, err)) return false;
    } else {
        if (!gemm_f16_nt(cublas, stream, T, C, C4, d_ffn_, B.fc2_w, d_norm_, 1.0f, 0.0f, err)) return false;
    }
    k_bias_gamma_res_f16<<<(tot_tc + 255) / 256, 256, 0, stream>>>(d_x, d_norm_, B.fc2_b, B.ffn_gamma, T, C);
    return true;
}

bool VibeVoiceCodec::run_encoder_body(cublasHandle_t cublas, cudaStream_t stream, const float* d_audio, int n_frames,
                                      float* d_latent_out, std::string& err) {
    const int n_samples = n_frames * frame_samples_;
    k_f32_to_f16<<<(n_samples + 255) / 256, 256, 0, stream>>>(d_audio, d_buf_a_, n_samples);

    int T = n_samples;
    __half* cur = d_buf_a_;
    __half* nxt = d_buf_b_;

    for (size_t i = 0; i < enc_stages_.size(); ++i) {
        int T_out = 0;
        if (i == 0) {
            if (!run_conv1d(cublas, stream, enc_stem_, cur, T, nxt, T_out, err)) return false;
        } else {
            if (!run_conv1d(cublas, stream, enc_down_[i - 1], cur, T, nxt, T_out, err)) return false;
        }
        std::swap(cur, nxt);
        T = T_out;
        for (auto& blk : enc_stages_[i]) {
            if (!run_block(cublas, stream, blk, cur, T, err)) return false;
        }
    }
    int T_final = 0;
    if (!run_conv1d(cublas, stream, enc_head_, cur, T, nxt, T_final, err)) return false;
    const int out_elems = T_final * cfg_.latent_dim;
    k_f16_to_f32_vc<<<(out_elems + 255) / 256, 256, 0, stream>>>(nxt, d_latent_out, out_elems);
    VC_CK_CUDA(cudaGetLastError(), err);
    return true;
}

bool VibeVoiceCodec::run_decoder_body(cublasHandle_t cublas, cudaStream_t stream, const float* d_latents, int n_frames,
                                      float* d_audio_out, std::string& err) {
    const int in_elems = n_frames * cfg_.latent_dim;
    k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, stream>>>(d_latents, d_buf_a_, in_elems);

    int T = n_frames;
    __half* cur = d_buf_a_;
    __half* nxt = d_buf_b_;

    for (size_t i = 0; i < dec_stages_.size(); ++i) {
        int T_out = 0;
        if (i == 0) {
            if (!run_conv1d(cublas, stream, dec_stem_, cur, T, nxt, T_out, err)) return false;
        } else {
            if (!run_convt1d(cublas, stream, dec_up_[i - 1], cur, T, nxt, T_out, err)) return false;
        }
        std::swap(cur, nxt);
        T = T_out;
        for (auto& blk : dec_stages_[i]) {
            if (!run_block(cublas, stream, blk, cur, T, err)) return false;
        }
    }
    int T_final = 0;
    if (!run_conv1d(cublas, stream, dec_head_, cur, T, nxt, T_final, err)) return false;
    k_f16_to_f32_vc<<<(T_final + 255) / 256, 256, 0, stream>>>(nxt, d_audio_out, T_final);
    VC_CK_CUDA(cudaGetLastError(), err);
    return true;
}

// ============================================================================
// Public APIs (chunked clip encode + graphed 1-frame streaming)
// ============================================================================

bool VibeVoiceCodec::encode_clip_host(cublasHandle_t cublas, cudaStream_t stream, const float* audio, int n_samples,
                                      std::vector<float>& out_latents, int chunk_frames, std::string& err) {
    if (chunk_frames <= 0) chunk_frames = 60;  // 8s @ 7.5 Hz
    if (n_samples <= 0) {
        out_latents.clear();
        return true;
    }
    const int total_frames = (n_samples + frame_samples_ - 1) / frame_samples_;
    const int pad_samples = total_frames * frame_samples_;
    const int used_chunk = std::min(chunk_frames, total_frames);
    if (!ensure_workspace(used_chunk, err)) return false;
    if (!reset_encoder_state(stream, err)) return false;

    float* d_in = nullptr;
    float* d_out = nullptr;
    VC_CK_CUDA(cudaMalloc(&d_in, (size_t)used_chunk * frame_samples_ * sizeof(float)), err);
    VC_CK_CUDA(cudaMalloc(&d_out, (size_t)used_chunk * cfg_.latent_dim * sizeof(float)), err);

    out_latents.resize((size_t)total_frames * cfg_.latent_dim);
    std::vector<float> chunk_pad((size_t)used_chunk * frame_samples_, 0.0f);

    bool ok = true;
    for (int f = 0; f < total_frames; f += used_chunk) {
        const int nf = std::min(used_chunk, total_frames - f);
        const int s_start = f * frame_samples_;
        const int s_need = nf * frame_samples_;
        const int s_avail = std::max(0, std::min(s_need, n_samples - s_start));
        if (s_avail > 0) std::memcpy(chunk_pad.data(), audio + s_start, (size_t)s_avail * sizeof(float));
        if (s_avail < s_need) std::memset(chunk_pad.data() + s_avail, 0, (size_t)(s_need - s_avail) * sizeof(float));
        if (cudaMemcpyAsync(d_in, chunk_pad.data(), (size_t)s_need * sizeof(float), cudaMemcpyHostToDevice, stream) !=
            cudaSuccess) {
            err = "cudaMemcpyAsync failed in encode_clip_host";
            ok = false;
            break;
        }
        if (!run_encoder_body(cublas, stream, d_in, nf, d_out, err)) {
            ok = false;
            break;
        }
        if (cudaMemcpyAsync(out_latents.data() + (size_t)f * cfg_.latent_dim, d_out,
                            (size_t)nf * cfg_.latent_dim * sizeof(float), cudaMemcpyDeviceToHost, stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "cudaMemcpyAsync/Sync D2H failed in encode_clip_host";
            ok = false;
            break;
        }
    }
    cudaError_t sync_e = cudaStreamSynchronize(stream);
    cudaFree(d_in);
    cudaFree(d_out);
    if (!ok) return false;
    if (sync_e != cudaSuccess) {
        err = std::string("cudaStreamSynchronize failed in encode_clip_host: ") + cudaGetErrorString(sync_e);
        return false;
    }
    (void)pad_samples;
    return true;
}

bool VibeVoiceCodec::encode_frame_t1(cublasHandle_t cublas, cudaStream_t stream, const float* d_audio_3200,
                                     float* d_latent_out, std::string& err) {
    if (!ensure_workspace(1, err)) return false;
    VC_CK_CUDA(cudaMemcpyAsync(d_g_enc_in_, d_audio_3200, (size_t)frame_samples_ * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               err);
    if (!enc_graph_) {
        // Capture directly (do NOT warm up on live state; callers reset state before real conversation, or capture on
        // first call and immediately replay!). Actually: capture executes nothing during capture, then launch runs it!
        cudaGraph_t g = nullptr;
        VC_CK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), err);
        bool ok = run_encoder_body(cublas, stream, d_g_enc_in_, 1, d_g_enc_out_, err);
        cudaError_t end_e = cudaStreamEndCapture(stream, &g);
        if (!ok || end_e != cudaSuccess || !g) {
            if (g) cudaGraphDestroy(g);
            err = ok ? std::string("enc cudaStreamEndCapture failed: ") + cudaGetErrorString(end_e) : err;
            return false;
        }
        cudaError_t inst_e = cudaGraphInstantiate(&enc_graph_, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (inst_e != cudaSuccess) {
            err = std::string("enc cudaGraphInstantiate failed: ") + cudaGetErrorString(inst_e);
            return false;
        }
    }
    VC_CK_CUDA(cudaGraphLaunch(enc_graph_, stream), err);
    VC_CK_CUDA(cudaMemcpyAsync(d_latent_out, d_g_enc_out_, (size_t)cfg_.latent_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               err);
    return true;
}

bool VibeVoiceCodec::decode_frame_t1(cublasHandle_t cublas, cudaStream_t stream, const float* d_latent_in,
                                     float* d_audio_3200, std::string& err) {
    if (!ensure_workspace(1, err)) return false;
    VC_CK_CUDA(cudaMemcpyAsync(d_g_dec_in_, d_latent_in, (size_t)cfg_.latent_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               err);
    if (!dec_graph_) {
        cudaGraph_t g = nullptr;
        VC_CK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), err);
        bool ok = run_decoder_body(cublas, stream, d_g_dec_in_, 1, d_g_dec_out_, err);
        cudaError_t end_e = cudaStreamEndCapture(stream, &g);
        if (!ok || end_e != cudaSuccess || !g) {
            if (g) cudaGraphDestroy(g);
            err = ok ? std::string("dec cudaStreamEndCapture failed: ") + cudaGetErrorString(end_e) : err;
            return false;
        }
        cudaError_t inst_e = cudaGraphInstantiate(&dec_graph_, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (inst_e != cudaSuccess) {
            err = std::string("dec cudaGraphInstantiate failed: ") + cudaGetErrorString(inst_e);
            return false;
        }
    }
    VC_CK_CUDA(cudaGraphLaunch(dec_graph_, stream), err);
    VC_CK_CUDA(cudaMemcpyAsync(d_audio_3200, d_g_dec_out_, (size_t)frame_samples_ * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               err);
    return true;
}

bool VibeVoiceCodec::decode_frames(cublasHandle_t cublas, cudaStream_t stream, const float* d_latents, int n_frames,
                                   float* d_audio_out, std::string& err) {
    if (!ensure_workspace(n_frames, err)) return false;
    return run_decoder_body(cublas, stream, d_latents, n_frames, d_audio_out, err);
}

}  // namespace strata::haru

// src/adapters/looped_adapter.cu - see looped_adapter.cuh.  Kernels, checkpoint loader and pass plan of the Looped adapter.
#include "looped_adapter.cuh"
#include "safetensors.hpp"

#include "../qwen35_common/qwen35_driver.hpp"
#include "../qwen35_common/qwen35_math.cuh"
#include "../qwen35_common/qwen35_ops.hpp"

#include "strata/artifact/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <utility>

namespace strata::adapters {

using namespace strata::qwen35_common;
#define CK(x) QWEN35_CK(x)

// ---------- Looped Adapter Kernels (CUDA-Graph Capture-Safe) ----------

// ---------- Looped Adapter Kernels (CUDA-Graph Capture-Safe) ----------

// Multi-token deterministic FP16 LoRA-A + optional gate:
//   z[t, k] = (gate ? gate[k] : 1.0f) * dot(A_f16[k, :], xin[t, :])
// where A_f16 is [r, n_in] FP16, xin is [NT, n_in] FP32, z is [NT, z_stride] FP32.
template <int NT>
__global__ void k_lora_a_gate_f16_mt(
    const __half* __restrict__ A,
    const float* __restrict__ xin,
    const float* __restrict__ gate,
    float* __restrict__ z,
    int n_in, int r, int z_stride) {
    const int k = blockIdx.x;
    if (k >= r) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const __half* ar = A + (size_t) k * n_in;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if ((n_in & 7) == 0 && ((((uintptr_t) ar | (uintptr_t) xin) & 15u) == 0)) {
        const uint4* a8 = (const uint4*) ar;
        const int n8 = n_in >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            const uint4 packed = a8[i];
            const __half2* h2 = (const __half2*) &packed;
            const float2 a0 = __half22float2(h2[0]);
            const float2 a1 = __half22float2(h2[1]);
            const float2 a2 = __half22float2(h2[2]);
            const float2 a3 = __half22float2(h2[3]);
            const int base4 = i << 1;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* x4 = (const float4*) (xin + (size_t) t * n_in);
                const float4 xlo = x4[base4];
                const float4 xhi = x4[base4 + 1];
                acc[t] = fmaf(a0.x, xlo.x, acc[t]);
                acc[t] = fmaf(a0.y, xlo.y, acc[t]);
                acc[t] = fmaf(a1.x, xlo.z, acc[t]);
                acc[t] = fmaf(a1.y, xlo.w, acc[t]);
                acc[t] = fmaf(a2.x, xhi.x, acc[t]);
                acc[t] = fmaf(a2.y, xhi.y, acc[t]);
                acc[t] = fmaf(a3.x, xhi.z, acc[t]);
                acc[t] = fmaf(a3.y, xhi.w, acc[t]);
            }
        }
    } else {
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
            const float av = __half2float(ar[i]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[t] = fmaf(av, xin[(size_t) t * n_in + i], acc[t]);
            }
        }
    }

    __shared__ float smem[8][NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) smem[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < NT) {
        const int t = threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w][t];
        if (gate != nullptr) s *= gate[k];
        z[(size_t) t * z_stride + k] = s;
    }
}

// Multi-token deterministic fused SwiGLU + FP16 LoRA-A + gate:
//   z[t, k] = gate[k] * dot(A_f16[k, :], silu(ff_g[t, :]) * ff_u[t, :])
template <int NT>
__global__ void k_lora_a_swiglu_gate_f16_mt(
    const __half* __restrict__ A,
    const float* __restrict__ ff_g,
    const float* __restrict__ ff_u,
    const float* __restrict__ gate,
    float* __restrict__ z,
    int n_in, int r, int z_stride) {
    const int k = blockIdx.x;
    if (k >= r) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const __half* ar = A + (size_t) k * n_in;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if ((n_in & 7) == 0 && ((((uintptr_t) ar | (uintptr_t) ff_g | (uintptr_t) ff_u) & 15u) == 0)) {
        const uint4* a8 = (const uint4*) ar;
        const int n8 = n_in >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            const uint4 packed = a8[i];
            const __half2* h2 = (const __half2*) &packed;
            const float2 a0 = __half22float2(h2[0]);
            const float2 a1 = __half22float2(h2[1]);
            const float2 a2 = __half22float2(h2[2]);
            const float2 a3 = __half22float2(h2[3]);
            const int base4 = i << 1;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* g4 = (const float4*) (ff_g + (size_t) t * n_in);
                const float4* u4 = (const float4*) (ff_u + (size_t) t * n_in);
                const float4 glo = g4[base4];
                const float4 ghi = g4[base4 + 1];
                const float4 ulo = u4[base4];
                const float4 uhi = u4[base4 + 1];
                acc[t] = fmaf(a0.x, d_silu(glo.x) * ulo.x, acc[t]);
                acc[t] = fmaf(a0.y, d_silu(glo.y) * ulo.y, acc[t]);
                acc[t] = fmaf(a1.x, d_silu(glo.z) * ulo.z, acc[t]);
                acc[t] = fmaf(a1.y, d_silu(glo.w) * ulo.w, acc[t]);
                acc[t] = fmaf(a2.x, d_silu(ghi.x) * uhi.x, acc[t]);
                acc[t] = fmaf(a2.y, d_silu(ghi.y) * uhi.y, acc[t]);
                acc[t] = fmaf(a3.x, d_silu(ghi.z) * uhi.z, acc[t]);
                acc[t] = fmaf(a3.y, d_silu(ghi.w) * uhi.w, acc[t]);
            }
        }
    } else {
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
            const float av = __half2float(ar[i]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const size_t off = (size_t) t * n_in + i;
                acc[t] = fmaf(av, d_silu(ff_g[off]) * ff_u[off], acc[t]);
            }
        }
    }

    __shared__ float smem[8][NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) smem[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < NT) {
        const int t = threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w][t];
        z[(size_t) t * z_stride + k] = s * gate[k];
    }
}

// Coalesced multi-token FP16 LoRA-B accumulation:
//   out[t, o] += sum_{k=0..r-1} B_t[k, o] * z[t, k]
// where B_t is [r, n_out] FP16 (row-major transposed [n_out, r]) and r <= 64.
template <int NT>
__global__ void k_lora_b_add_f16_mt(
    const __half* __restrict__ B_t,
    const float* __restrict__ z,
    float* __restrict__ out,
    int n_out, int r, int z_stride) {
    __shared__ float sz[NT][64];
    for (int idx = threadIdx.x; idx < NT * r; idx += blockDim.x) {
        const int t = idx / r;
        const int k = idx - t * r;
        sz[t][k] = z[(size_t) t * z_stride + k];
    }
    __syncthreads();

    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int k = 0; k < r; ++k) {
        const float bv = __half2float(B_t[(size_t) k * n_out + o]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = fmaf(bv, sz[t][k], acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        out[(size_t) t * n_out + o] += acc[t];
    }
}

// Multiply z[T, r] columns by gate[r] and cast to FP16 for prefill cublasGemmEx (T > gemm_t)
__global__ void k_lora_scale_cols_f16(
    const float* __restrict__ z_f32,
    const float* __restrict__ gate,
    __half* __restrict__ z_f16,
    int r, int T) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (int64_t) T * r) {
        z_f16[idx] = __float2half(z_f32[idx] * gate[idx % r]);
    }
}

// Pre-fold GDN alpha/beta LoRA once at load time:
//   dst[o, i] = base[o, i] + sum_{k=0..r-1} (B_t[k, o] * gate[k]) * A[k, i]
__global__ void k_fold_lora_f16_to_f32(
    const float* __restrict__ base,
    const __half* __restrict__ A,
    const __half* __restrict__ B_t,
    const float* __restrict__ gate,
    float* __restrict__ dst,
    int n_in, int n_out, int r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = blockIdx.y;
    if (i >= n_in || o >= n_out) return;
    float acc = base[(size_t) o * n_in + i];
    for (int k = 0; k < r; ++k) {
        const float bg = __half2float(B_t[(size_t) k * n_out + o]) * gate[k];
        acc = fmaf(bg, __half2float(A[(size_t) k * n_in + i]), acc);
    }
    dst[(size_t) o * n_in + i] = acc;
}

// WorkspaceEntry preparation:
//   ns = rmsnorm(s_prev, norm_s, eps=1e-5)
//   na = rmsnorm(anchor, norm_a, eps=1e-5)
//   cat_out = [ns, na]   shat_out = ns * sqrt(mean(anchor^2)+1e-6) / sqrt(mean(ns^2)+1e-6)
__global__ void k_workspace_entry_prep(
    const float* __restrict__ anchor,
    const float* __restrict__ s_prev,
    const float* __restrict__ w_s,
    const float* __restrict__ w_a,
    float* __restrict__ cat_out,
    float* __restrict__ shat_out,
    int N) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* af = anchor + (size_t) t * N;
    const float* sf = s_prev + (size_t) t * N;
    float* cat_ns = cat_out + (size_t) t * (2 * N);
    float* cat_na = cat_ns + N;
    float* shat = shat_out + (size_t) t * N;

    float ss = 0.0f, aa = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float sv = sf[i], av = af[i];
        ss += sv * sv;
        aa += av * av;
    }
    const float r_s = rsqrtf(block_sum(ss, sh) / (float) N + 1e-5f);
    const float aa_mean = block_sum(aa, sh) / (float) N;
    const float r_a = rsqrtf(aa_mean + 1e-5f);
    const float af_rms = sqrtf(aa_mean + 1e-6f);

    float ns_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float nsv = sf[i] * r_s * w_s[i];
        const float nav = af[i] * r_a * w_a[i];
        cat_ns[i] = nsv;
        cat_na[i] = nav;
        shat[i] = nsv;
        ns_sq += nsv * nsv;
    }
    const float ns_rms = sqrtf(block_sum(ns_sq, sh) / (float) N + 1e-6f);
    const float match_scale = af_rms / ns_rms;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        shat[i] *= match_scale;
    }
}

// Fused coalesced FP16 multi-token WorkspaceEntry B-proj + combine:
//   delta[t, c] = sum_{k=0..127} B_t[k, c] * z[t, k]
//   out[t, c]   = anchor[t, c] + gs_eff[c] * (shat[t, c] - anchor[t, c]) + gm_eff[c] * delta[t, c]
template <int NT>
__global__ void k_workspace_entry_b_combine_f16_mt(
    const __half* __restrict__ B_t,
    const float* __restrict__ z,
    const float* __restrict__ anchor,
    const float* __restrict__ shat,
    const float* __restrict__ gs_eff,
    const float* __restrict__ gm_eff,
    float* __restrict__ out,
    int N) {
    __shared__ float sz[NT][128];
    for (int idx = threadIdx.x; idx < NT * 128; idx += blockDim.x) {
        sz[idx >> 7][idx & 127] = z[idx];
    }
    __syncthreads();

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) return;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        const float bv = __half2float(B_t[(size_t) k * N + c]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(bv, sz[t][k], acc[t]);
    }

    const float gs = gs_eff[c];
    const float gm = gm_eff[c];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const size_t off = (size_t) t * N + c;
        const float a = anchor[off];
        out[off] = a + gs * (shat[off] - a) + gm * acc[t];
    }
}

// Fused coalesced FP16 multi-token CrossPassMixer B-proj + residual y_add + combine:
//   xv      = x[t, c] + (y_add ? y_add[t, c] : 0)
//   x[t, c] = xv + dk_eff[c] * xv + g_eff[c] * delta[t, c]
template <int NT>
__global__ void k_cross_pass_b_combine_f16_mt(
    const __half* __restrict__ B_t,
    const float* __restrict__ z,
    float* __restrict__ x,
    const float* __restrict__ y_add,
    const float* __restrict__ dk_eff,
    const float* __restrict__ g_eff,
    int N) {
    __shared__ float sz[NT][128];
    for (int idx = threadIdx.x; idx < NT * 128; idx += blockDim.x) {
        sz[idx >> 7][idx & 127] = z[idx];
    }
    __syncthreads();

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) return;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        const float bv = __half2float(B_t[(size_t) k * N + c]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(bv, sz[t][k], acc[t]);
    }

    const float dk = dk_eff[c];
    const float gg = g_eff[c];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const size_t off = (size_t) t * N + c;
        const float xv = x[off] + (y_add ? y_add[off] : 0.0f);
        x[off] = xv + dk * xv + gg * acc[t];
    }
}

__global__ void k_workspace_entry_combine(
    const float* __restrict__ anchor,
    const float* __restrict__ shat,
    const float* __restrict__ delta,
    const float* __restrict__ gs_eff,
    const float* __restrict__ gm_eff,
    float* __restrict__ out,
    int N, int T) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) T * N) return;
    const int c = (int) (idx % N);
    const float a = anchor[idx];
    out[idx] = a + gs_eff[c] * (shat[idx] - a) + gm_eff[c] * delta[idx];
}

__global__ void k_cross_pass_combine(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ dk_eff,
    const float* __restrict__ g_eff,
    int N, int T) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) T * N) return;
    const int c = (int) (idx % N);
    const float xv = x[idx];
    x[idx] = xv + dk_eff[c] * xv + g_eff[c] * delta[idx];
}

__global__ void k_loopcd_hidden(
    const float* __restrict__ m_prev,
    const float* __restrict__ m_ref,
    float* __restrict__ out,
    int N, float omega) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* mp = m_prev + (size_t) t * N;
    const float* mr = m_ref + (size_t) t * N;
    float* dst = out + (size_t) t * N;

    float ref_sq = 0.0f, raw_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = mp[i];
        const float d = v + omega * (v - mr[i]);
        ref_sq += v * v;
        raw_sq += d * d;
    }
    const float ref_rms = sqrtf(block_sum(ref_sq, sh) / (float) N + 1e-6f);
    const float raw_rms = sqrtf(block_sum(raw_sq, sh) / (float) N + 1e-6f);
    const float scale = ref_rms / raw_rms;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = mp[i];
        dst[i] = (v + omega * (v - mr[i])) * scale;
    }
}

// ---------- options ----------

bool LoopOptions::parse(const std::string& a, Args& args) {
    if (a == "--loop-adapter") path = args.value();
    else if (a == "--loop-config") config = args.value();
    else if (a == "--loop-passes") passes = args.value_int();
    else if (a == "--loop-cd-omega") cd_omega = args.value_float();
    else if (a == "--loop-cd-ref") {
        const std::string r = args.value();
        if (r != "prev" && r != "first") {
            std::fprintf(stderr, "%s: invalid --loop-cd-ref %s (use prev|first)\n", prog(), r.c_str());
            std::exit(2);
        }
        cd_ref_first = (r == "first");
    } else if (a == "--loop-skip-prefill") skip_prefill = true;
    else if (a == "--loop-b-kr") transfer_k_rope = true;
    else return false;
    return true;
}

std::string LoopOptions::check_files() const {
    if (path.empty()) return {};
    for (const std::string& f : {path, config})
        if (!f.empty() && !std::ifstream(f, std::ios::binary)) return "cannot open " + f;
    if (passes != -1 && (passes < 1 || passes > LoopAdapter::kMaxPasses))
        return "invalid --loop-passes " + std::to_string(passes) + " (must be 1.." + std::to_string(LoopAdapter::kMaxPasses) + ")";
    return {};
}

// ---------- Host Loader & Folded Adapter State ----------

LoopAdapter::~LoopAdapter() {
    for (void* p : device_allocs) cudaFree(p);
}

float* LoopAdapter::alloc_vec(size_t n, std::string& err) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
        err = "cudaMalloc failed in LoopAdapter (" + std::to_string(n * sizeof(float)) + " bytes)";
        return nullptr;
    }
    device_allocs.push_back(p);
    return (float*) p;
}

float* LoopAdapter::upload_vec(const float* src, size_t n, std::string& err) {
    float* p = alloc_vec(n, err);
    if (!p) return nullptr;
    if (cudaMemcpy(p, src, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cudaMemcpy failed in LoopAdapter";
        return nullptr;
    }
    return p;
}

__half* LoopAdapter::upload_f16(const float* src, size_t n, std::string& err) {
    std::vector<__half> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = __float2half(src[i]);
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(__half)) != cudaSuccess) {
        err = "cudaMalloc f16 failed in LoopAdapter (" + std::to_string(n * sizeof(__half)) + " bytes)";
        return nullptr;
    }
    device_allocs.push_back(p);
    if (cudaMemcpy(p, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cudaMemcpy f16 failed in LoopAdapter";
        return nullptr;
    }
    return (__half*) p;
}

__half* LoopAdapter::upload_f16_transposed(const float* src, int rows, int cols, std::string& err) {
    const size_t n = (size_t) rows * cols;
    std::vector<__half> h(n);
    for (int o = 0; o < rows; ++o) {
        const float* sr = src + (size_t) o * cols;
        for (int k = 0; k < cols; ++k) {
            h[(size_t) k * rows + o] = __float2half(sr[k]);
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(__half)) != cudaSuccess) {
        err = "cudaMalloc f16_t failed in LoopAdapter (" + std::to_string(n * sizeof(__half)) + " bytes)";
        return nullptr;
    }
    device_allocs.push_back(p);
    if (cudaMemcpy(p, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cudaMemcpy f16_t failed in LoopAdapter";
        return nullptr;
    }
    return (__half*) p;
}

static bool parse_loop_config_json(const std::string& path, LoopConfigJson& cfg, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) { err = "cannot open loop config " + path; return false; }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    auto read_num = [&](const char* key, double& out) -> bool {
        const std::string pat = std::string("\"") + key + "\"";
        size_t k = txt.find(pat);
        if (k == std::string::npos) return false;
        k = txt.find(':', k + pat.size());
        if (k == std::string::npos) return false;
        ++k;
        while (k < txt.size() && (txt[k] == ' ' || txt[k] == '\t' || txt[k] == '\n' || txt[k] == '\r')) ++k;
        char* endp = nullptr;
        double v = std::strtod(txt.c_str() + k, &endp);
        if (endp == txt.c_str() + k) return false;
        out = v;
        return true;
    };
    double v = 0.0;
    if (read_num("core_start", v)) cfg.core_start = (int) std::llround(v);
    if (read_num("core_end", v)) cfg.core_end = (int) std::llround(v);
    if (read_num("lora_alpha", v)) cfg.lora_alpha = (float) v;
    if (read_num("coda_lora_layers", v)) cfg.coda_lora_layers = (int) std::llround(v);
    if (read_num("T_max", v)) cfg.T_max = (int) std::llround(v);
    return true;
}

static bool extract_f32(
    const std::map<std::string, SfTensor>& tmap,
    const std::vector<uint8_t>& fbuf,
    const std::string& name,
    std::set<std::string>& used,
    std::vector<float>& out,
    std::vector<int64_t>* out_shape,
    std::string& err) {
    auto it = tmap.find(name);
    if (it == tmap.end()) {
        err = "missing tensor in loop adapter: " + name;
        return false;
    }
    const SfTensor& t = it->second;
    used.insert(name);
    size_t elems = 1;
    for (int64_t d : t.shape) elems *= (size_t) d;
    out.resize(elems);
    const uint8_t* src = fbuf.data() + t.off_begin;
    if (t.dtype == "F32") {
        std::memcpy(out.data(), src, elems * 4);
    } else if (t.dtype == "BF16") {
        for (size_t i = 0; i < elems; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, src + 2 * i, 2);
            out[i] = strata::bf16_to_fp32(b);
        }
    } else if (t.dtype == "F16") {
        for (size_t i = 0; i < elems; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, src + 2 * i, 2);
            out[i] = strata::fp16_to_fp32(h);
        }
    } else {
        err = "unsupported dtype " + t.dtype + " for " + name;
        return false;
    }
    if (out_shape) *out_shape = t.shape;
    return true;
}

bool LoopAdapter::load(const TrunkModel& m, const LoopOptions& o, std::string& err) {
    const int T = (o.passes < 0) ? 3 : o.passes;
    const int n_layers = m.n_layers, N = m.n_embd, FF = m.n_ff, H = m.n_head, HKV = m.n_head_kv, HD = m.head_dim;
    const int HK = m.ssm_k_heads, HV = m.ssm_v_heads, Sdim = m.ssm_state_size, C = m.ssm_conv_channels;
    if (T < 1 || T > kMaxPasses) {
        err = "invalid --loop-passes " + std::to_string(T) + " (must be 1.." + std::to_string(kMaxPasses) + ")";
        return false;
    }
    LoopConfigJson cfg;
    std::string cfg_path = o.config;
    if (cfg_path.empty()) {
        const size_t dot = o.path.rfind('.');
        if (dot != std::string::npos) {
            std::string cand = o.path.substr(0, dot) + ".json";
            std::ifstream chk(cand);
            if (chk.good()) cfg_path = cand;
        }
    }
    if (!cfg_path.empty()) {
        if (!parse_loop_config_json(cfg_path, cfg, err)) return false;
    }

    core_start = cfg.core_start;
    core_end = cfg.core_end;
    lora_alpha = cfg.lora_alpha;
    coda_lora_layers = cfg.coda_lora_layers;
    max_slot = std::max(0, cfg.T_max - 2);
    num_passes = T;
    cd_omega = o.cd_omega;
    cd_ref_first = o.cd_ref_first;
    n_base_gdn = m.n_gdn;
    n_base_attn = m.n_attn;

    if (core_start < 0 || core_end > n_layers || core_start >= core_end ||
        core_end + coda_lora_layers > n_layers) {
        err = "invalid loop layer range core=[" + std::to_string(core_start) + "," +
              std::to_string(core_end) + "), coda_loras=" + std::to_string(coda_lora_layers) +
              " vs n_layers=" + std::to_string(n_layers);
        return false;
    }

    std::vector<uint8_t> fbuf;
    std::map<std::string, SfTensor> tmap;
    size_t data_base = 0;
    if (!parse_safetensors(o.path, fbuf, tmap, data_base, err)) return false;

    std::set<std::string> used;
    auto get = [&](const std::string& name, std::vector<float>& out,
                   const std::vector<int64_t>& exp_shape) -> bool {
        std::vector<int64_t> sh;
        if (!extract_f32(tmap, fbuf, name, used, out, &sh, err)) return false;
        if (!exp_shape.empty() && sh != exp_shape) {
            err = "shape mismatch for " + name;
            return false;
        }
        return true;
    };

    // GGUF permutes GDN V heads from HF [HK, HV/HK] to [HV/HK, HK]: dst[i] = src[perm_v[i]]
    const int v_per_k = HV / HK;
    const int qk_dim = 2 * HK * Sdim;
    std::vector<int> perm_v((size_t) HV);
    for (int i = 0; i < HV; ++i) perm_v[(size_t) i] = (i % HK) * v_per_k + (i / HK);

    enum PermKind { PERM_NONE = 0, PERM_ROWS_HV = 1, PERM_ROWS_GDN_QKV = 2, PERM_COLS_GDN_OUT = 3 };

    auto permute_lora_host = [&](std::vector<float>& buf, int rows, int cols, PermKind pk) {
        if (pk == PERM_NONE) return;
        std::vector<float> tmp(buf.size());
        if (pk == PERM_ROWS_HV) {
            for (int i = 0; i < HV; ++i) {
                const int si = perm_v[(size_t) i];
                std::memcpy(tmp.data() + (size_t) i * cols, buf.data() + (size_t) si * cols, (size_t) cols * 4);
            }
        } else if (pk == PERM_ROWS_GDN_QKV) {
            std::memcpy(tmp.data(), buf.data(), (size_t) qk_dim * cols * 4);
            for (int i = 0; i < HV; ++i) {
                const int si = perm_v[(size_t) i];
                const size_t dst_row = (size_t) (qk_dim + i * Sdim);
                const size_t src_row = (size_t) (qk_dim + si * Sdim);
                std::memcpy(tmp.data() + dst_row * cols, buf.data() + src_row * cols, (size_t) Sdim * cols * 4);
            }
        } else if (pk == PERM_COLS_GDN_OUT) {
            for (int r = 0; r < rows; ++r) {
                const float* sr = buf.data() + (size_t) r * cols;
                float* dr = tmp.data() + (size_t) r * cols;
                for (int i = 0; i < HV; ++i) {
                    const int si = perm_v[(size_t) i];
                    std::memcpy(dr + (size_t) i * Sdim, sr + (size_t) si * Sdim, (size_t) Sdim * 4);
                }
            }
        }
        buf.swap(tmp);
    };

    // 1. Parse & upload workspace_entry
    {
        std::vector<float> ns, na, ea, eb, gsb, gsp, gsr, gmb, gmp, gmr;
        std::vector<int64_t> sh_gsp, sh_gsr, sh_gmp, sh_gmr;
        if (!get("workspace_entry.norm_s.weight", ns, {N}) ||
            !get("workspace_entry.norm_a.weight", na, {N}) ||
            !get("workspace_entry.entry_a", ea, {128, 2 * N}) ||
            !get("workspace_entry.entry_b", eb, {N, 128}) ||
            !get("workspace_entry.g_state_base", gsb, {N}) ||
            !extract_f32(tmap, fbuf, "workspace_entry.g_state_pass", used, gsp, &sh_gsp, err) ||
            !extract_f32(tmap, fbuf, "workspace_entry.g_state_rem", used, gsr, &sh_gsr, err) ||
            !get("workspace_entry.g_mix_base", gmb, {N}) ||
            !extract_f32(tmap, fbuf, "workspace_entry.g_mix_pass", used, gmp, &sh_gmp, err) ||
            !extract_f32(tmap, fbuf, "workspace_entry.g_mix_rem", used, gmr, &sh_gmr, err)) {
            return false;
        }
        const int ns_slots = (int) sh_gsp[0];
        if (T > 1) {
            if (!(entry.norm_s = upload_vec(ns.data(), ns.size(), err)) ||
                !(entry.norm_a = upload_vec(na.data(), na.size(), err)) ||
                !(entry.entry_a = upload_f16(ea.data(), ea.size(), err)) ||
                !(entry.entry_b_t = upload_f16_transposed(eb.data(), N, 128, err))) return false;
            std::vector<float> buf_s((size_t) N), buf_m((size_t) N);
            for (int p = 1; p < T; ++p) {
                const int p_slot = p - 1;
                const int pi = std::max(0, std::min(p_slot, std::min(ns_slots - 1, max_slot)));
                const int ri = std::max(0, std::min(T - 1 - p, std::min(ns_slots - 1, max_slot)));
                for (int c = 0; c < N; ++c) {
                    buf_s[(size_t) c] = std::tanh(gsb[(size_t) c] + gsp[(size_t) pi * N + c] + gsr[(size_t) ri * N + c]);
                    buf_m[(size_t) c] = gmb[(size_t) c] + gmp[(size_t) pi * N + c] + gmr[(size_t) ri * N + c];
                }
                if (!(entry.gs_eff[p_slot] = upload_vec(buf_s.data(), N, err)) ||
                    !(entry.gm_eff[p_slot] = upload_vec(buf_m.data(), N, err))) return false;
            }
        }
    }

    // Helper for parsing & folding LoRA
    auto parse_lora_raw = [&](const std::string& pfx, bool is_core, int n_in, int n_out,
                              PermKind pk_a, PermKind pk_b,
                              std::vector<float>& a, std::vector<float>& b,
                              std::vector<float>& pd, std::vector<float>& rd,
                              int& r_out, int& ns_slots_out) -> bool {
        std::vector<int64_t> sh_a, sh_b, sh_pd, sh_rd;
        if (!extract_f32(tmap, fbuf, pfx + ".lora_a", used, a, &sh_a, err) ||
            !extract_f32(tmap, fbuf, pfx + ".lora_b", used, b, &sh_b, err)) {
            return false;
        }
        if (sh_a.size() != 2 || sh_b.size() != 2 || sh_a[1] != n_in || sh_b[0] != n_out || sh_a[0] != sh_b[1]) {
            err = "LoRA shape mismatch at " + pfx + " expected (" + std::to_string(n_out) + "," + std::to_string(n_in) + ")";
            return false;
        }
        r_out = (int) sh_a[0];
        if (r_out > 64) {
            err = "LoRA rank > 64 not supported at " + pfx + ": " + std::to_string(r_out);
            return false;
        }
        ns_slots_out = 0;
        if (is_core) {
            if (!extract_f32(tmap, fbuf, pfx + ".pass_delta", used, pd, &sh_pd, err) ||
                !extract_f32(tmap, fbuf, pfx + ".rem_delta", used, rd, &sh_rd, err)) {
                return false;
            }
            ns_slots_out = (int) sh_pd[0];
        }
        if (T > 1) {
            permute_lora_host(a, r_out, n_in, pk_a);
            permute_lora_host(b, n_out, r_out, pk_b);
        }
        return true;
    };

    auto fill_gate = [&](bool is_core, int r, int ns_slots,
                         const std::vector<float>& pd, const std::vector<float>& rd,
                         int p_slot, std::vector<float>& gv) {
        const float scale = (r > 0 && lora_alpha > 0.0f) ? (lora_alpha / (float) r) : (r > 0 ? 1.0f : 0.0f);
        gv.resize((size_t) r);
        if (is_core) {
            const int p = p_slot + 1;
            const int pi = std::max(0, std::min(p_slot, std::min(ns_slots - 1, max_slot)));
            const int ri = std::max(0, std::min(T - 1 - p, std::min(ns_slots - 1, max_slot)));
            for (int k = 0; k < r; ++k) {
                gv[(size_t) k] = (1.0f + pd[(size_t) pi * r + k] + rd[(size_t) ri * r + k]) * scale;
            }
        } else {
            std::fill(gv.begin(), gv.end(), scale);
        }
    };

    auto load_lora = [&](const std::string& pfx, bool is_core, int n_in, int n_out,
                         PermKind pk_a, PermKind pk_b, LoopLoraMat& dst,
                         std::vector<float>* b_host_out = nullptr) -> bool {
        std::vector<float> a, b, pd, rd;
        int r = 0, ns_slots = 0;
        if (!parse_lora_raw(pfx, is_core, n_in, n_out, pk_a, pk_b, a, b, pd, rd, r, ns_slots)) {
            return false;
        }
        if (T <= 1) return true;

        dst.n_in = n_in;
        dst.n_out = n_out;
        dst.r = r;
        dst.active = true;
        if (b_host_out) *b_host_out = b;
        if (!(dst.a = upload_f16(a.data(), a.size(), err)) ||
            !(dst.b_t = upload_f16_transposed(b.data(), n_out, r, err))) return false;

        const int n_slots = is_core ? (T - 1) : 1;
        std::vector<float> gv;
        for (int p_slot = 0; p_slot < n_slots; ++p_slot) {
            fill_gate(is_core, r, ns_slots, pd, rd, p_slot, gv);
            if (!(dst.gate[p_slot] = upload_vec(gv.data(), r, err))) return false;
        }
        return true;
    };

    auto fold_gdn_lora = [&](const std::string& pfx, bool is_core, int n_in, int n_out,
                             const float* base_w, const float* eff_out[4]) -> bool {
        std::vector<float> a, b, pd, rd;
        int r = 0, ns_slots = 0;
        if (!parse_lora_raw(pfx, is_core, n_in, n_out, PERM_NONE, PERM_ROWS_HV, a, b, pd, rd, r, ns_slots)) {
            return false;
        }
        if (T <= 1) return true;
        if (!base_w) {
            err = "null base GDN weight for pre-folding " + pfx;
            return false;
        }

        std::vector<__half> ha(a.size()), hbt(b.size());
        for (size_t i = 0; i < a.size(); ++i) ha[i] = __float2half(a[i]);
        for (int o = 0; o < n_out; ++o) {
            const float* sr = b.data() + (size_t) o * r;
            for (int k = 0; k < r; ++k) hbt[(size_t) k * n_out + o] = __float2half(sr[k]);
        }

        struct CudaTmp {
            void* p = nullptr;
            ~CudaTmp() { if (p) cudaFree(p); }
        } d_a, d_bt, d_g;

        if (cudaMalloc(&d_a.p, ha.size() * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&d_bt.p, hbt.size() * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&d_g.p, (size_t) r * sizeof(float)) != cudaSuccess) {
            err = "cudaMalloc temp failed during GDN pre-fold";
            return false;
        }
        if (cudaMemcpy(d_a.p, ha.data(), ha.size() * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_bt.p, hbt.data(), hbt.size() * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cudaMemcpy temp failed during GDN pre-fold";
            return false;
        }

        const int n_slots = is_core ? (T - 1) : 1;
        std::vector<float> gv;
        const dim3 grid((n_in + 255) / 256, n_out);
        for (int p_slot = 0; p_slot < n_slots; ++p_slot) {
            fill_gate(is_core, r, ns_slots, pd, rd, p_slot, gv);
            if (cudaMemcpy(d_g.p, gv.data(), (size_t) r * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "cudaMemcpy gate failed during GDN pre-fold";
                return false;
            }
            float* dst = alloc_vec((size_t) n_out * n_in, err);
            if (!dst) return false;
            k_fold_lora_f16_to_f32<<<grid, 256>>>(
                base_w, (const __half*) d_a.p, (const __half*) d_bt.p, (const float*) d_g.p,
                dst, n_in, n_out, r);
            eff_out[p_slot] = dst;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "cudaDeviceSynchronize failed during GDN pre-fold";
            return false;
        }
        return true;
    };

    auto load_layer_loras = [&](int lid, const std::string& pfx, bool is_core, LoopLayerLoras& ll) -> bool {
        if (!m.layers[(size_t) lid].full_attn) {
            const Layer& base = m.layers[(size_t) lid];
            if (!load_lora(pfx + ".linear_attn.in_proj_qkv", is_core, N, C, PERM_NONE, PERM_ROWS_GDN_QKV, ll.gdn_qkv) ||
                !fold_gdn_lora(pfx + ".linear_attn.in_proj_a", is_core, N, HV, base.alpha, ll.alpha_eff) ||
                !fold_gdn_lora(pfx + ".linear_attn.in_proj_b", is_core, N, HV, base.beta, ll.beta_eff) ||
                !load_lora(pfx + ".linear_attn.out_proj", is_core, HV * Sdim, N, PERM_COLS_GDN_OUT, PERM_NONE, ll.gdn_out)) {
                return false;
            }
        } else {
            std::vector<float> k_lora_b;
            if (!load_lora(pfx + ".self_attn.q_proj", is_core, N, H * HD * 2, PERM_NONE, PERM_NONE, ll.attn_q) ||
                !load_lora(pfx + ".self_attn.k_proj", is_core, N, HKV * HD,  PERM_NONE, PERM_NONE, ll.attn_k, &k_lora_b) ||
                !load_lora(pfx + ".self_attn.v_proj", is_core, N, HKV * HD,  PERM_NONE, PERM_NONE, ll.attn_v) ||
                !load_lora(pfx + ".self_attn.o_proj", is_core, H * HD, N,    PERM_NONE, PERM_NONE, ll.attn_o)) {
                return false;
            }
            if (o.transfer_k_rope && T > 1 && ll.attn_k.active) {
                const int n_rot = m.n_rot;
                const int r = ll.attn_k.r;
                std::vector<float> b_kr((size_t) HKV * n_rot * r);
                for (int g = 0; g < HKV; ++g) {
                    const float* src_g = k_lora_b.data() + (size_t) g * HD * r;
                    float* dst_g = b_kr.data() + (size_t) g * n_rot * r;
                    std::memcpy(dst_g, src_g, (size_t) n_rot * r * sizeof(float));
                }
                ll.attn_k_rope.n_in = N;
                ll.attn_k_rope.n_out = HKV * n_rot;
                ll.attn_k_rope.r = r;
                ll.attn_k_rope.a = ll.attn_k.a;
                const int n_slots = is_core ? (T - 1) : 1;
                for (int p_slot = 0; p_slot < n_slots; ++p_slot) {
                    ll.attn_k_rope.gate[p_slot] = ll.attn_k.gate[p_slot];
                }
                if (!(ll.attn_k_rope.b_t = upload_f16_transposed(b_kr.data(), HKV * n_rot, r, err))) return false;
                ll.attn_k_rope.active = true;
            }
        }
        if (!load_lora(pfx + ".mlp.up_proj",   is_core, N, FF, PERM_NONE, PERM_NONE, ll.mlp_up) ||
            !load_lora(pfx + ".mlp.down_proj", is_core, FF, N, PERM_NONE, PERM_NONE, ll.mlp_down)) {
            return false;
        }
        return true;
    };

    // 3. Parse core mixers + core LoRAs
    const int clen = core_len();
    mixers.resize((size_t) clen);
    core_loras.resize((size_t) clen);
    for (int i = 0; i < clen; ++i) {
        const int lid = core_start + i;
        const std::string mpfx = "core_steps." + std::to_string(i) + ".mixer.";
        std::vector<float> nw, ma, mb, gam, gp, gr, dk, dkp, dkr;
        std::vector<int64_t> sh_gp, sh_gr, sh_dkp, sh_dkr;
        if (!get(mpfx + "norm.weight", nw, {N}) ||
            !get(mpfx + "mix_a", ma, {128, N}) ||
            !get(mpfx + "mix_b", mb, {N, 128}) ||
            !get(mpfx + "gamma", gam, {N}) ||
            !extract_f32(tmap, fbuf, mpfx + "gamma_pass", used, gp, &sh_gp, err) ||
            !extract_f32(tmap, fbuf, mpfx + "gamma_rem", used, gr, &sh_gr, err) ||
            !get(mpfx + "delta_kappa", dk, {N}) ||
            !extract_f32(tmap, fbuf, mpfx + "dkappa_pass", used, dkp, &sh_dkp, err) ||
            !extract_f32(tmap, fbuf, mpfx + "dkappa_rem", used, dkr, &sh_dkr, err)) {
            return false;
        }
        if (T > 1) {
            LoopCrossPassMixer& mx = mixers[(size_t) i];
            if (!(mx.norm = upload_vec(nw.data(), nw.size(), err)) ||
                !(mx.mix_a = upload_f16(ma.data(), ma.size(), err)) ||
                !(mx.mix_b_t = upload_f16_transposed(mb.data(), N, 128, err))) return false;
            const int ns_slots = (int) sh_gp[0];
            std::vector<float> buf_g((size_t) N), buf_d((size_t) N);
            for (int p = 1; p < T; ++p) {
                const int p_slot = p - 1;
                const int pi = std::max(0, std::min(p_slot, std::min(ns_slots - 1, max_slot)));
                const int ri = std::max(0, std::min(T - 1 - p, std::min(ns_slots - 1, max_slot)));
                for (int c = 0; c < N; ++c) {
                    buf_g[(size_t) c] = gam[(size_t) c] + gp[(size_t) pi * N + c] + gr[(size_t) ri * N + c];
                    buf_d[(size_t) c] = dk[(size_t) c] + dkp[(size_t) pi * N + c] + dkr[(size_t) ri * N + c];
                }
                if (!(mx.g_eff[p_slot]  = upload_vec(buf_g.data(), N, err)) ||
                    !(mx.dk_eff[p_slot] = upload_vec(buf_d.data(), N, err))) return false;
            }
        }
        if (!load_layer_loras(lid, "core_steps." + std::to_string(i) + ".layer", true, core_loras[(size_t) i])) {
            return false;
        }
    }

    // 4. Parse coda LoRAs
    coda_loras.resize((size_t) coda_lora_layers);
    for (int j = 0; j < coda_lora_layers; ++j) {
        const int lid = core_end + j;
        if (!load_layer_loras(lid, "coda." + std::to_string(j), false, coda_loras[(size_t) j])) {
            return false;
        }
    }

    if (used.size() != tmap.size()) {
        err = "loop adapter had unconsumed tensors (" + std::to_string(tmap.size() - used.size()) + " unused out of " + std::to_string(tmap.size()) + ")";
        return false;
    }

    // 5. Build virtual KV / GDN slot mappings
    core_gdn_local.assign((size_t) clen, -1);
    core_attn_local.assign((size_t) clen, -1);
    std::vector<int> core_gdn_layers, core_attn_layers;
    for (int i = 0; i < clen; ++i) {
        const int lid = core_start + i;
        if (m.layers[(size_t) lid].full_attn) {
            core_attn_local[(size_t) i] = (int) core_attn_layers.size();
            core_attn_layers.push_back(lid);
        } else {
            core_gdn_local[(size_t) i] = (int) core_gdn_layers.size();
            core_gdn_layers.push_back(lid);
        }
    }
    n_core_gdn = (int) core_gdn_layers.size();
    n_core_attn = (int) core_attn_layers.size();
    n_gdn_slots = n_base_gdn + (T - 1) * n_core_gdn;
    n_attn_slots = n_base_attn + (T - 1) * n_core_attn;

    gdn_slot_to_layer.resize((size_t) n_gdn_slots);
    attn_slot_to_layer.resize((size_t) n_attn_slots);
    int gi = 0, qi = 0;
    for (int lid = 0; lid < n_layers; ++lid) {
        if (m.layers[(size_t) lid].full_attn) attn_slot_to_layer[(size_t) qi++] = lid;
        else                   gdn_slot_to_layer[(size_t) gi++] = lid;
    }
    for (int p = 1; p < T; ++p) {
        for (int c = 0; c < n_core_gdn; ++c) {
            gdn_slot_to_layer[(size_t) (n_base_gdn + (p - 1) * n_core_gdn + c)] = core_gdn_layers[(size_t) c];
        }
        for (int c = 0; c < n_core_attn; ++c) {
            attn_slot_to_layer[(size_t) (n_base_attn + (p - 1) * n_core_attn + c)] = core_attn_layers[(size_t) c];
        }
    }

    loaded = true;
    std::fprintf(stderr, "%s: Looped adapter loaded (%zu/%zu tensors, FP16+pre-fold GDN, core=[%d,%d), coda_loras=%d, T=%d, cd_omega=%.3f ref=%s, b_kr=%d, gdn_slots=%d, attn_slots=%d, alpha=%.1f)\n",
                 prog(),
                 used.size(), tmap.size(), core_start, core_end, coda_lora_layers, num_passes,
                 cd_omega, cd_ref_first ? "first" : "prev", o.transfer_k_rope ? 1 : 0, n_gdn_slots, n_attn_slots, lora_alpha);
    return true;
}

// ---------- the adapter running ----------

static void gemm_f16(TrunkEngine& e, cublasOperation_t op, int rows, int cols, int inner, const __half* A, int lda, const __half* B, int ldb,
                     float beta, float* out, int ldo, const char* what) {
    const float one = 1.0f;
    if (cublasGemmEx(e.blas, op, CUBLAS_OP_N, rows, cols, inner, &one, A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, &beta,
                     out, CUDA_R_32F, ldo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: cublasGemmEx %s failed\n", prog(), what);
        std::exit(1);
    }
}

/// The LoRAs of one layer in one pass.
class LoopPatch : public LayerPatch {
public:
    LoopPatch(LoopedPlan& plan, const LoopLayerLoras& loras, int p_slot) : p(plan), l(loras), slot(p_slot) {}

    void add(TrunkEngine& e, Proj which, const float* xin, const __half* xin_f16, float* out, int T) override {
        const LoopLoraMat& w = mat(which);
        if (!w.active) return;
        const float* gate = w.gate[slot];
        if (T <= e.gemm_t) {
            for (int t0 = 0; t0 < T; t0 += 4) {
                const int nt = std::min(4, T - t0);
                const float* xr = xin + (size_t) t0 * w.n_in;
                float* orow = out + (size_t) t0 * w.n_out;
                if      (nt == 1) chunk<1>(e, w, gate, xr, orow);
                else if (nt == 2) chunk<2>(e, w, gate, xr, orow);
                else if (nt == 3) chunk<3>(e, w, gate, xr, orow);
                else              chunk<4>(e, w, gate, xr, orow);
            }
        } else {
            gemm_f16(e, CUBLAS_OP_T, w.r, T, w.n_in, w.a, w.n_in, xin_f16, w.n_in, 0.0f, p.lora_z, w.r, "lora_a");
            k_lora_scale_cols_f16<<<grid1((int64_t) T * w.r), kThreads, 0, e.st>>>(p.lora_z, gate, p.lora_z16, w.r, T);
            gemm_f16(e, CUBLAS_OP_N, w.n_out, T, w.r, w.b_t, w.n_out, p.lora_z16, w.r, 1.0f, out, w.n_out, "lora_b");
        }
    }

    void add_ffn_down(TrunkEngine& e, const float* fg, const float* fu, float* out, int T) override {
        const LoopLoraMat& w = l.mlp_down;
        if (!w.active) return;
        const float* gate = w.gate[slot];
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int nt = std::min(4, T - t0);
            const float* gr = fg + (size_t) t0 * w.n_in;
            const float* ur = fu + (size_t) t0 * w.n_in;
            float* orow = out + (size_t) t0 * w.n_out;
            if      (nt == 1) swiglu_chunk<1>(e, w, gate, gr, ur, orow);
            else if (nt == 2) swiglu_chunk<2>(e, w, gate, gr, ur, orow);
            else if (nt == 3) swiglu_chunk<3>(e, w, gate, gr, ur, orow);
            else              swiglu_chunk<4>(e, w, gate, gr, ur, orow);
        }
    }

    const float* gdn_alpha(const float* base) const override { return l.alpha_eff[slot] ? l.alpha_eff[slot] : base; }
    const float* gdn_beta(const float* base) const override { return l.beta_eff[slot] ? l.beta_eff[slot] : base; }

private:
    const LoopLoraMat& mat(Proj which) const {
        switch (which) {
        case Proj::GdnQkv: return l.gdn_qkv;
        case Proj::GdnOut: return l.gdn_out;
        case Proj::AttnQ: return l.attn_q;
        case Proj::AttnK: return l.attn_k;
        case Proj::AttnV: return l.attn_v;
        case Proj::AttnO: return l.attn_o;
        case Proj::AttnKRope: return l.attn_k_rope;
        case Proj::FfnUp: return l.mlp_up;
        default: return l.mlp_down;
        }
    }
    template <int NT>
    void chunk(TrunkEngine& e, const LoopLoraMat& w, const float* gate, const float* xin, float* out) {
        k_lora_a_gate_f16_mt<NT><<<w.r, kThreads, 0, e.st>>>(w.a, xin, gate, p.lora_z, w.n_in, w.r, w.r);
        k_lora_b_add_f16_mt<NT><<<(w.n_out + 127) / 128, 128, 0, e.st>>>(w.b_t, p.lora_z, out, w.n_out, w.r, w.r);
    }
    template <int NT>
    void swiglu_chunk(TrunkEngine& e, const LoopLoraMat& w, const float* gate, const float* fg, const float* fu, float* out) {
        k_lora_a_swiglu_gate_f16_mt<NT><<<w.r, kThreads, 0, e.st>>>(w.a, fg, fu, gate, p.lora_z, w.n_in, w.r, w.r);
        k_lora_b_add_f16_mt<NT><<<(w.n_out + 127) / 128, 128, 0, e.st>>>(w.b_t, p.lora_z, out, w.n_out, w.r, w.r);
    }

    LoopedPlan& p;
    const LoopLayerLoras& l;
    int slot;
};

bool LoopedPlan::attach(Engine& e, const TrunkModel& m, const LoopOptions& o, std::string& err) {
    if (o.path.empty()) return true;
    if (!ad.load(m, o, err)) return false;
    if (ad.num_passes <= 1) return true;
    e.plan = this;
    e.single_pass_prefill = o.skip_prefill;
    if (o.skip_prefill) {
        std::fprintf(stderr, "%s: --loop-skip-prefill enabled (T=1 single-pass prefill + D2D state sync, full T=%d decode)\n",
                     prog(), ad.num_passes);
    }
    return true;
}

void LoopedPlan::alloc(Engine& e) {
    const size_t T = (size_t) std::max(e.max_chunk, Engine::kMaxVerify), N = (size_t) e.m->n_embd;
    anchor   = (float*) e.dalloc(T * N * 4);
    m0       = (float*) e.dalloc(T * N * 4);
    m_prev   = (float*) e.dalloc(T * N * 4);
    m_penult = (float*) e.dalloc(T * N * 4);
    cat      = (float*) e.dalloc(T * 2 * N * 4);
    shat     = (float*) e.dalloc(T * N * 4);
    tmp128   = (float*) e.dalloc(T * 128 * 4);
    delta    = (float*) e.dalloc(T * N * 4);
    lora_z   = (float*) e.dalloc(T * 64 * 4);
    lora_z16 = (__half*) e.dalloc(T * 128 * sizeof(__half));
}

template <int NT>
static void workspace_entry_chunk(TrunkEngine& e, const LoopWorkspaceEntry& we, int p_slot, const float* cat, float* z,
                                  const float* anchor, const float* shat, float* x, int N) {
    k_lora_a_gate_f16_mt<NT><<<128, kThreads, 0, e.st>>>(we.entry_a, cat, nullptr, z, 2 * N, 128, 128);
    k_workspace_entry_b_combine_f16_mt<NT><<<(N + 127) / 128, 128, 0, e.st>>>(
        we.entry_b_t, z, anchor, shat, we.gs_eff[p_slot], we.gm_eff[p_slot], x, N);
}

void LoopedPlan::workspace_entry(Engine& e, int p_slot, int T) {
    const int N = e.m->n_embd;
    const LoopWorkspaceEntry& we = ad.entry;
    k_workspace_entry_prep<<<T, kThreads, 0, e.st>>>(anchor, m_prev, we.norm_s, we.norm_a, cat, shat, N);
    if (T <= e.gemm_t) {
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int nt = std::min(4, T - t0);
            const float* c = cat + (size_t) t0 * (2 * N);
            const float* a = anchor + (size_t) t0 * N;
            const float* s = shat + (size_t) t0 * N;
            float* xr = e.x + (size_t) t0 * N;
            if      (nt == 1) workspace_entry_chunk<1>(e, we, p_slot, c, tmp128, a, s, xr, N);
            else if (nt == 2) workspace_entry_chunk<2>(e, we, p_slot, c, tmp128, a, s, xr, N);
            else if (nt == 3) workspace_entry_chunk<3>(e, we, p_slot, c, tmp128, a, s, xr, N);
            else              workspace_entry_chunk<4>(e, we, p_slot, c, tmp128, a, s, xr, N);
        }
    } else {
        ops::to_f16(e.st, cat, e.x16, (int64_t) T * 2 * N);
        gemm_f16(e, CUBLAS_OP_T, 128, T, 2 * N, we.entry_a, 2 * N, e.x16, 2 * N, 0.0f, tmp128, 128, "entry_a");
        ops::to_f16(e.st, tmp128, lora_z16, (int64_t) T * 128);
        gemm_f16(e, CUBLAS_OP_N, N, T, 128, we.entry_b_t, N, lora_z16, 128, 0.0f, delta, N, "entry_b");
        k_workspace_entry_combine<<<grid1((int64_t) T * N), kThreads, 0, e.st>>>(
            anchor, shat, delta, we.gs_eff[p_slot], we.gm_eff[p_slot], e.x, N, T);
    }
}

template <int NT>
static void cross_pass_chunk(TrunkEngine& e, const LoopCrossPassMixer& mx, int p_slot, const float* shat, float* z, float* x,
                             const float* y_add, int N) {
    k_lora_a_gate_f16_mt<NT><<<128, kThreads, 0, e.st>>>(mx.mix_a, shat, nullptr, z, N, 128, 128);
    k_cross_pass_b_combine_f16_mt<NT><<<(N + 127) / 128, 128, 0, e.st>>>(
        mx.mix_b_t, z, x, y_add, mx.dk_eff[p_slot], mx.g_eff[p_slot], N);
}

void LoopedPlan::cross_pass_mixer(Engine& e, int p_slot, int step_idx, int T, const float* y_add) {
    const int N = e.m->n_embd;
    const LoopCrossPassMixer& mx = ad.mixers[(size_t) step_idx];
    ops::rms(e.st, m_prev, mx.norm, shat, N, T, 1e-5f);
    if (T <= e.gemm_t) {
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int nt = std::min(4, T - t0);
            const float* s = shat + (size_t) t0 * N;
            float* xr = e.x + (size_t) t0 * N;
            const float* ya = y_add ? (y_add + (size_t) t0 * N) : nullptr;
            if      (nt == 1) cross_pass_chunk<1>(e, mx, p_slot, s, tmp128, xr, ya, N);
            else if (nt == 2) cross_pass_chunk<2>(e, mx, p_slot, s, tmp128, xr, ya, N);
            else if (nt == 3) cross_pass_chunk<3>(e, mx, p_slot, s, tmp128, xr, ya, N);
            else              cross_pass_chunk<4>(e, mx, p_slot, s, tmp128, xr, ya, N);
        }
    } else {
        if (y_add) ops::add(e.st, e.x, y_add, (int64_t) T * N);
        ops::to_f16(e.st, shat, e.x16, (int64_t) T * N);
        gemm_f16(e, CUBLAS_OP_T, 128, T, N, mx.mix_a, N, e.x16, N, 0.0f, tmp128, 128, "mix_a");
        ops::to_f16(e.st, tmp128, lora_z16, (int64_t) T * 128);
        gemm_f16(e, CUBLAS_OP_N, N, T, 128, mx.mix_b_t, N, lora_z16, 128, 0.0f, delta, N, "mix_b");
        k_cross_pass_combine<<<grid1((int64_t) T * N), kThreads, 0, e.st>>>(
            e.x, delta, mx.dk_eff[p_slot], mx.g_eff[p_slot], N, T);
    }
}

void LoopedPlan::run_layers(Engine& e, const ForwardArgs& a) {
    const TrunkModel& m = *e.m;
    const int T = a.T, N = m.n_embd;
    const int cs = ad.core_start, ce = ad.core_end, clen = ce - cs, LT = ad.num_passes;
    const size_t row_bytes = (size_t) T * N * 4;
    const auto keep = [&](float* dst, const float* src) { CK(cudaMemcpyAsync(dst, src, row_bytes, cudaMemcpyDeviceToDevice, e.st)); };

    // 1. Prelude L0..cs-1
    for (int l = 0; l < cs; ++l) e.run_layer(m.layers[(size_t) l], a, l > 0);
    e.add_residual(T);
    keep(anchor, e.x);

    // 2. Core pass 0
    for (int l = cs; l < ce; ++l) e.run_layer(m.layers[(size_t) l], a, l > cs);
    e.add_residual(T);
    keep(m_prev, e.x);
    if (ad.cd_ref_first) keep(m0, e.x);
    if (e.on_core_pass_exit) e.on_core_pass_exit(0, e.x, T, N);

    // 3. Extra core passes p = 1..LT-1
    for (int pass = 1; pass < LT; ++pass) {
        const int p_slot = pass - 1;
        keep(m_penult, m_prev);
        workspace_entry(e, p_slot, T);
        for (int i = 0; i < clen; ++i) {
            cross_pass_mixer(e, p_slot, i, T, (i > 0) ? e.y : nullptr);
            const Layer& ly = m.layers[(size_t) (cs + i)];
            LoopPatch patch(*this, ad.core_loras[(size_t) i], p_slot);
            e.run_layer(ly, a, false, ly.full_attn ? -1 : ad.core_gdn_slot(cs + i, pass),
                        ly.full_attn ? ad.core_attn_slot(cs + i, pass) : -1, &patch);
        }
        e.add_residual(T);
        keep(m_prev, e.x);
        if (e.on_core_pass_exit) e.on_core_pass_exit(pass, e.x, T, N);
    }

    // 4. LoopCD-Hidden extrapolation (x already holds m_prev when omega == 0)
    if (ad.cd_omega != 0.0f && LT >= 2) {
        k_loopcd_hidden<<<T, kThreads, 0, e.st>>>(m_prev, ad.cd_ref_first ? m0 : m_penult, e.x, N, ad.cd_omega);
    }

    // 5. Coda Lce..n_layers-1
    for (int l = ce; l < m.n_layers; ++l) {
        const Layer& ly = m.layers[(size_t) l];
        if (l < ce + ad.coda_lora_layers) {
            LoopPatch patch(*this, ad.coda_loras[(size_t) (l - ce)], 0);
            e.run_layer(ly, a, l > ce, ly.gdn_idx, ly.attn_idx, &patch);
        } else {
            e.run_layer(ly, a, l > ce);
        }
    }
    e.add_residual(T);
}

void LoopedPlan::sync_prefill_state(Engine& e, int p0, int p1) {
    if (p1 <= p0) return;
    for (int lid = ad.core_start; lid < ad.core_end; ++lid) {
        const Layer& ly = e.m->layers[(size_t) lid];
        for (int pass = 1; pass < ad.num_passes; ++pass) {
            if (ly.full_attn) e.attn_copy_range(ad.core_attn_slot(lid, pass), ly.attn_idx, p0, p1);
            else              e.copy_gdn_slot(ad.core_gdn_slot(lid, pass), ly.gdn_idx);
        }
    }
}

}  // namespace strata::adapters

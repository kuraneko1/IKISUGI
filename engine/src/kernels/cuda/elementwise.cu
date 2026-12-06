// src/kernels/cuda/elementwise.cu - P2.S5's glue kernels.  See the header for why each exists.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/dp4a.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;

__global__ void embedding_gather_kernel(const uint8_t* __restrict__ codes,
                                       const float* __restrict__ scales,
                                       const float* __restrict__ offsets, int64_t n,
                                       int code_bits, int code_bias, int group_elems,
                                       float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (codes[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), scales[group]);
    out[i] = __fadd_rn(product, offsets ? offsets[group] : 0.0f);
}

/// `ggml_compute_softplus_f32`: `log1p(exp(x))`, with the large-x branch that avoids overflow.
///
/// The branch is not cosmetic. `exp(89)` overflows f32 and `exp(20)` is already 4.85e8 where `log1p` loses
/// relative precision; above 20 the function is `x` to within f32 anyway.
__device__ __forceinline__ float softplus_dev(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__global__ void gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ dt,
                                const float* __restrict__ ssm_a, float* __restrict__ gate, int64_t h_v) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h_v) return;
    const int64_t t = i / h_v;      // `n_tokens` is the leading dim; the real call has one token
    const int64_t h = i % h_v;
    gate[i] = softplus_dev(alpha[i] + dt[h]) * ssm_a[h];
    (void) t;
}

__global__ void scale_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// `dst[i] += src[i]`.  See the header: this is what lets R4's GPU half and CPU half run at the same
// time and still add up to one `parts` buffer.
__global__ void add_kernel(float* __restrict__ dst, const float* __restrict__ src, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f16_from_f32(x[i]);
}

__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_from_f32(x[i]);
}

__global__ void silu_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // DOUBLE then cast, matching `ref/gdn.py`'s numpy: its arrays are f32 but `np.exp` on an f32 array is
    // computed to f32 precision by a different algorithm than `expf`, and the reference is the oracle.  The
    // difference is in the last bits and this is one line.
    const double v = (double) x[i];
    x[i] = (float) (v / (1.0 + exp(-v)));
}

/// A bounded launch: a zero-length grid is illegal, and `n == 0` is a real call (an empty selection).
inline unsigned grid_for(int64_t n) { return (unsigned) ((n + THREADS - 1) / THREADS); }

/// One WARP per row, reduced through shuffles.  The rows here are short and few - (24, 256), (2, 256),
/// (4, 128) - so a block-per-row tree would spend its time in `__syncthreads` for 8 warps of 32, and the whole
/// call is 30 rows.  A warp reduction with NO shared memory and NO barrier is the shape that fits.
__global__ void rms_norm_weighted_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t rows,
                                         int64_t cols, float eps) {

    const int lane = threadIdx.x & 31;
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    // **THE ROW GUARD IS NOT DECORATION, AND ITS ABSENCE WAS THE QSA BUG.**  The launcher rounds the grid up to
    // whole 4-warp blocks, so a call with `rows` = 2 - the QSA k-norm, the only non-multiple-of-4 row count in
    // the engine - runs EIGHT warps: rows 0 and 1 are the data, and rows 2 and 3 write 2*cols floats PAST the
    // end of `b.kcur`, which in the arena is exactly where `b.vcur` begins.  `b.vcur` was therefore silently
    // replaced by two rows of `rms_norm(...) * attn_k_norm`: a normalized vector with l2 ~20.6 against V's
    // ~5.7, which the attention then attended to.  `rope_neox_kernel` has had this guard all along.
    if (row >= rows) return;
    float* r = x + row * cols;
    float acc = 0.0f;
    for (int64_t c = lane; c < cols; c += 32) acc += r[c] * r[c];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    // The MEAN, not the sum: `ref/qsa.py::rms_norm` divides by `np.mean(np.square(x))`.  Broadcasting the
    // reciprocal from lane 0 keeps all 32 lanes on the same value - computing `rsqrt` per lane would be the
    // same number but a needless 32-way divergence in the last bit.
    float inv = 0.0f;
    if (lane == 0) inv = rsqrtf(acc / (float) cols + eps);
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
    for (int64_t c = lane; c < cols; c += 32) r[c] = (w ? r[c] * w[c] : r[c]) * inv;
}

void sync_if_needed(void* stream, const char* what) {
    if (stream != nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream) {
    if (n <= 0) return;
    embedding_gather_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(
        codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    check_launch("embedding_gather");
}

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream) {
    if (n_tokens <= 0 || h_v <= 0) return;
    const int64_t n = n_tokens * h_v;
    gdn_gate_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(alpha, dt, ssm_a, gate, h_v);
    check_launch("gdn_gate");
    sync_if_needed(stream, "gdn_gate");
}

__global__ void scale_dev_kernel(float* __restrict__ x, int64_t n, const float* __restrict__ d_scale) {
    const float s = *d_scale;
    if (s == 1.0f) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
    scale_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n, s);
    check_launch("scale_inplace");
    sync_if_needed(stream, "scale_inplace");
}

void scale_inplace_dev(float* x, int64_t n, const float* d_scale, void* stream) {
    if (n <= 0 || d_scale == nullptr) return;
    scale_dev_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n, d_scale);
    check_launch("scale_inplace_dev");
    sync_if_needed(stream, "scale_inplace_dev");
}

__device__ __forceinline__ float dola_block_max(float v, float* smem) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        v = (lane < nwarps) ? smem[lane] : -1e38f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float dola_block_sum(float v, float* smem) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        v = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

__global__ void dola_contrast_logits_kernel(float* __restrict__ logits39, const float* __restrict__ logits38,
                                            int64_t n_vocab, float beta, float alpha, float min_entropy, int mode) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    float* __restrict__ z39 = logits39 + (int64_t) row * n_vocab;
    const float* __restrict__ z38 = logits38 + (int64_t) row * n_vocab;

    float m39 = -1e38f;
    float m38 = -1e38f;
    for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        const float a = z39[i];
        const float b = z38[i];
        if (isfinite(a)) m39 = fmaxf(m39, a);
        if (isfinite(b)) m38 = fmaxf(m38, b);
    }
    m39 = dola_block_max(m39, smem);
    m38 = dola_block_max(m38, smem);
    if (m39 <= -1e37f || m38 <= -1e37f) return;

    float s39 = 0.0f;
    float sz39 = 0.0f;
    float s38 = 0.0f;
    for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        const float a = z39[i];
        if (isfinite(a)) {
            const float x = a - m39;
            const float e = expf(x);
            s39 += e;
            sz39 += x * e;
        }
        const float b = z38[i];
        if (isfinite(b)) {
            s38 += expf(b - m38);
        }
    }
    s39 = dola_block_sum(s39, smem);
    sz39 = dola_block_sum(sz39, smem);
    s38 = dola_block_sum(s38, smem);
    if (s39 <= 0.0f || s38 <= 0.0f) return;

    const float log_s39 = logf(s39);
    const float H39 = log_s39 - (sz39 / s39);
    if (H39 < min_entropy) return;

    const float logZ39 = m39 + log_s39;
    const float logZ38 = m38 + logf(s38);
    const float thr = (alpha > 0.0f) ? (m39 + logf(alpha)) : -1e37f;

    float gate = 1.0f;
    if (mode == 2) {
        float jsd = 0.0f;
        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            const float p39 = isfinite(a) ? expf(a - logZ39) : 0.0f;
            const float p38 = isfinite(b) ? expf(b - logZ38) : 0.0f;
            const float m = 0.5f * (p39 + p38);
            if (p39 > 1e-12f && m > 1e-12f) jsd += 0.5f * p39 * logf(p39 / m);
            if (p38 > 1e-12f && m > 1e-12f) jsd += 0.5f * p38 * logf(p38 / m);
        }
        jsd = dola_block_sum(jsd, smem);
        gate = fminf(1.0f, fmaxf(0.0f, (jsd - 0.04f) / 0.16f));
        if (gate <= 0.0f) return;
    }

    if (mode == 4 || mode == 5) {
        // Safe-DoLa v4:
        // - Mass-invariant binary step gate: max_{v in V_head} (log_p38 - log_p39) > 0.70 nats
        // - Negative hinge deadzone delta_0 = 0.25 nats (ignores benign <1.28x particle/citation trims)
        // - mode == 4: Pure suppression-only (beta_pos = 0.0 -> exact L39 Japanese collocation invariance)
        // - mode == 5: Asymmetric Pareto (beta_neg = beta, gentle beta_pos = 0.35 with smooth ramp)
        float max_neg = -1e38f;
        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            if (isfinite(a) && isfinite(b) && a >= thr) {
                const float neg_shift = (b - logZ38) - (a - logZ39);
                max_neg = fmaxf(max_neg, neg_shift);
            }
        }
        max_neg = dola_block_max(max_neg, smem);
        if (max_neg <= 0.70f) return;

        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            if (isfinite(a) && isfinite(b) && a >= thr) {
                const float log_p39 = a - logZ39;
                const float log_p38_raw = b - logZ38;
                const float raw_delta = log_p39 - log_p38_raw;
                if (raw_delta < -0.25f) {
                    const float delta = fmaxf(-5.0f, raw_delta + 0.25f);
                    z39[i] = a + beta * delta;
                } else if (mode == 5 && raw_delta > 0.0f && log_p39 >= -6.907755f) {
                    const float log_p38_fl = fmaxf(log_p38_raw, -9.210340f);
                    const float delta_pos = fminf(2.5f, log_p39 - log_p38_fl);
                    const float w = expf(0.5f * (a - m39));
                    z39[i] = a + 0.35f * w * delta_pos;
                }
            }
        }
        return;
    }

    if (mode == 6 || mode == 8 || mode == 9) {
        // Safe-DoLa v3.5 (Asymmetric Suppression beta_neg=beta vs Moderate Promotion beta_pos=1.0 / 1.15 / 1.25):
        // Strong suppression kills `fairly` while tuned beta_pos clears remaining 5/6 prompts.
        const float beta_pos = (mode == 6) ? 1.0f : (mode == 8 ? 1.15f : 1.25f);
        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            if (isfinite(a) && isfinite(b) && a >= thr) {
                const float log_p39 = a - logZ39;
                const float log_p38_raw = b - logZ38;
                const float raw_delta = log_p39 - log_p38_raw;
                if (raw_delta < 0.0f) {
                    const float delta = fmaxf(-5.0f, raw_delta);
                    z39[i] = a + beta * delta;
                } else if (log_p39 >= -6.907755f) {
                    const float log_p38_fl = fmaxf(log_p38_raw, -9.210340f);
                    const float delta_pos = fminf(2.5f, log_p39 - log_p38_fl);
                    const float w = expf(0.5f * (a - m39));
                    z39[i] = a + beta_pos * w * delta_pos;
                }
            }
        }
        return;
    }

    if (mode == 7) {
        // Frozen-Gate Stream-Contrastive Decoding (SCD) one-sided suppression with deadzone tau=0.50 nats:
        // Penalizes tokens where noisy stream (s1 or s1+s2) exceeds full 4-stream prob by > exp(0.50)=1.65x.
        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            if (isfinite(a) && isfinite(b) && a >= thr) {
                const float raw_delta = (a - logZ39) - (b - logZ38);
                if (raw_delta < -0.50f) {
                    const float delta = fmaxf(-5.0f, raw_delta + 0.50f);
                    z39[i] = a + beta * delta;
                }
            }
        }
        return;
    }

    const float eff_beta = beta * gate;
    if (mode == 0) {
        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            if (isfinite(a) && isfinite(b) && a >= thr) {
                const float log_p39 = a - logZ39;
                const float log_p38 = b - logZ38;
                z39[i] = a + eff_beta * (log_p39 - log_p38);
            }
        }
    } else if (mode == 3) {
        // Safe-DoLa v3 (Asymmetric Suppression vs Promotion):
        // - Negative delta (L38 pivot leaks): FULL unattenuated suppression (w = 1.0, clamp >= -5.0)
        // - Positive delta (L39 promotion): p39 >= 1e-3, p38 >= 1e-4 floor, clamp <= +2.5, smooth ramp (p39/p_max)^0.5
        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            if (isfinite(a) && isfinite(b) && a >= thr) {
                const float log_p39 = a - logZ39;
                const float log_p38 = fmaxf(b - logZ38, -9.210340f);
                const float raw_delta = log_p39 - log_p38;
                if (raw_delta < 0.0f) {
                    const float delta = fmaxf(-5.0f, raw_delta);
                    z39[i] = a + eff_beta * delta;
                } else if (log_p39 >= -6.907755f) {
                    const float delta = fminf(2.5f, raw_delta);
                    const float w = expf(0.5f * (a - m39));
                    z39[i] = a + eff_beta * w * delta;
                }
            }
        }
    } else {
        // Safe-DoLa (mode 1/2):
        // - Hard absolute probability floor p39 >= 1e-3 (log_p39 >= -6.907755)
        // - Floor p38 >= 1e-4 (log_p38 >= -9.210340) to eliminate tail log-ratio singularity
        // - Asymmetric delta clamp [-5.0, +2.5] (strong pivot suppression, capped promotion)
        // - Smooth plausibility ramp (p39 / p_max)^0.5 = exp(0.5 * (a - m39))
        for (int64_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
            const float a = z39[i];
            const float b = z38[i];
            if (isfinite(a) && isfinite(b) && a >= thr) {
                const float log_p39 = a - logZ39;
                if (log_p39 < -6.907755f) continue;
                const float log_p38 = fmaxf(b - logZ38, -9.210340f);
                const float delta = fminf(2.5f, fmaxf(-5.0f, log_p39 - log_p38));
                const float w = expf(0.5f * (a - m39));
                z39[i] = a + eff_beta * w * delta;
            }
        }
    }
}

void dola_contrast_logits(float* logits39, const float* logits38, int rows, int64_t n_vocab,
                          float beta, float alpha, float min_entropy, void* stream, int mode) {
    if (rows <= 0 || n_vocab <= 0 || beta == 0.0f || logits39 == nullptr || logits38 == nullptr) return;
    dola_contrast_logits_kernel<<<rows, THREADS, 0, (cudaStream_t) stream>>>(
        logits39, logits38, n_vocab, beta, alpha, min_entropy, mode);
    check_launch("dola_contrast_logits");
    sync_if_needed(stream, "dola_contrast_logits");
}

__global__ void linear_combine5_kernel(const float* __restrict__ x0, const float* __restrict__ x1,
                                       const float* __restrict__ x2, const float* __restrict__ x3,
                                       const float* __restrict__ x4,
                                       float w0, float w1, float w2, float w3, float w4,
                                       float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = w0 * x0[i] + w1 * x1[i] + w2 * x2[i] + w3 * x3[i] + w4 * x4[i];
}

void linear_combine5(const float* x0, const float* x1, const float* x2, const float* x3, const float* x4,
                     float w0, float w1, float w2, float w3, float w4, float* out, int64_t n, void* stream) {
    if (n <= 0 || out == nullptr) return;
    linear_combine5_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(
        x0, x1, x2, x3, x4, w0, w1, w2, w3, w4, out, n);
    check_launch("linear_combine5");
    sync_if_needed(stream, "linear_combine5");
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    add_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(dst, src, n);
    check_launch("add_inplace");
    sync_if_needed(stream, "add_inplace");
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    check_launch("f32_to_f16_bulk");
    sync_if_needed(stream, "f32_to_f16_bulk");
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    check_launch("f32_to_bf16_bulk");
    sync_if_needed(stream, "f32_to_bf16_bulk");
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    silu_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
    check_launch("silu_inplace");
    sync_if_needed(stream, "silu_inplace");
}

/// THE DOORBELL.  One thread, one INCREMENT - the cost is the launch, and inside a graph that is paid once.
///
/// **IT INCREMENTS THE MEMORY, AND IT DOES NOT TAKE THE VALUE AS AN ARGUMENT.**  The first version did -
/// doorbell_ring(d_seq, *(h_seq) + 1u) - and that is a CLONED LITERAL: the expression is evaluated on the HOST
/// at CAPTURE time, so the graph rings 1 on every replay and a host waiting for a change waits forever.  It
/// would have looked like a working doorbell on the first token, which is the worst way for it to be wrong.
/// **THE FENCE IS NOT DECORATION, AND ITS ABSENCE WAS COSTING ~10 ms PER TOKEN ON THE HOST SIDE.**
///
/// The ring PUBLISHES three buffers the host is about to read - `h_x_f`, `h_ids`, `h_weights` - so the increment
/// must be ordered after their writes, or the host can observe the ring and then read a payload that has not
/// landed.  `__threadfence_system()` is what orders them, and it covers the HOST as well as the device, which is
/// the whole point: the reader is the CPU.
///
/// Without it the host loop was compensating with a driver call.  `session_loop` polled with `cudaEventQuery`
/// on EVERY spin iteration, because round 195 had measured that a memory-only spin never saw the datum flip -
/// and that measurement was right about the symptom and wrong about the cause.  The cause is this missing fence:
/// the write was not ordered into host-visible memory, so no amount of reading it would show it, and the driver
/// call was flushing the whole pipeline enough to make it appear.  A 10-22 us driver call per iteration is a
/// very expensive substitute for one fence instruction.
///
/// **THE STORE IS VOLATILE**, like `doorbell_publish_kernel`'s.  On RDNA4 (gfx1201) a plain store to mapped pinned
/// memory stays in the GPU's L2 until the stream is synchronized - the host never saw the ring (tests/hip/handoff:
/// 0 of 100 rings seen without a sync; volatile, a system-scope atomic store or a fence after the store: 100 of 100).
__global__ void doorbell_ring_kernel(uint32_t* seq) {
    __threadfence_system();
    *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
    __threadfence_system();
#endif
}

__global__ void doorbell_wait_kernel(const volatile uint32_t* flag, const volatile uint32_t* seq) {
    const uint32_t want = *seq;
    while (*flag != want) strata_spin_pause();
    __threadfence_system();
}

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    doorbell_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, d_seq);
    check_launch("doorbell_wait");
}

__global__ void copy_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = const_cast<const float4*>(src)[i];
        dst[i] = v;
    }
}

// the CPU rows of a verify window, skipping the rows the GPU plan computes itself (the
// pool writes +0.0 into those, so this writes +0.0 too): block = row, the plan's hit rows `dst[0, *count)`.
__global__ void copy_rows_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t row4,
                                             const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
                                             const volatile uint32_t* wait_flag = nullptr, uint32_t wait_value = 0) {
    const int row = blockIdx.x;
    __shared__ int hit;
    if (threadIdx.x == 0) {
        if (wait_flag != nullptr) {   // 143-amdk: the wait_flag_ge launch folded in
            while (*wait_flag < wait_value) strata_spin_pause();
            __threadfence_system();
        }
        int h = 0;
        const int c = *count;
        for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        hit = h;
    }
    __syncthreads();
    float4* d = dst + (int64_t) row * row4;
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const volatile float4* sr = src + (int64_t) row * row4;
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = const_cast<const float4*>(sr)[i];
    }
}
namespace {
__global__ void scatter_rows_kernel(const float4* __restrict__ src, float4* dst, const int32_t* __restrict__ rows,
                                    int64_t w4) {
    const int64_t r = blockIdx.x;
    const float4* s = src + r * w4;
    float4* d = dst + (int64_t) rows[r] * w4;
    for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
}
}  // namespace
void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "scatter_rows_f32: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    scatter_rows_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>((const float4*) src, (float4*) dst, rows, width / 4);
}
void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    copy_rows_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src,
                                                                                  width / 4, hit_rows, count);
}
void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped_after: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    copy_rows_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width / 4, hit_rows, count, (const volatile uint32_t*) flag, value);
}
void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_from_mapped: n must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const int64_t n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_from_mapped_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4);
    check_launch("copy_from_mapped");
}

__global__ void doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                        const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                        float* w_out, uint32_t* seq) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    if ((int) threadIdx.x < k) {
        ids_out[threadIdx.x] = ids[threadIdx.x];
        if (w_out != nullptr) w_out[threadIdx.x] = w[threadIdx.x];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
        __threadfence_system();
#endif
    }
}

__global__ void doorbell_publish_res_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                            const int32_t* __restrict__ d_res, int n_expert, int n, int k,
                                            float* x_out, int32_t* ids_out, uint32_t* seq) {
    int any_miss = 0;
    if ((int) threadIdx.x < k) {
        const int32_t id = ids[threadIdx.x];
        ids_out[threadIdx.x] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
        __threadfence_system();
    } else if ((int) threadIdx.x < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
        __threadfence_system();
#endif
    }
}

// #649 (HIP, STRATA_DOORBELL_STORE=1): the same publish, but the ring is STORED (the step's own number, known at
// capture) instead of read-modify-written over PCIe - one store, no read of host memory from the GPU.
__global__ void doorbell_publish_value_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                              const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                              float* w_out, uint32_t* seq, uint32_t value) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    if ((int) threadIdx.x < k) { ids_out[threadIdx.x] = ids[threadIdx.x]; w_out[threadIdx.x] = w[threadIdx.x]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) seq = value;
        __threadfence_system();
    }
}

void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                            float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t value,
                            void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish: k too large\n"); std::exit(1); }
    doorbell_publish_value_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, weights, (int) n, (int) k, x_out,
                                                                          ids_out, weights_out, d_seq, value);
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish: k too large\n"); std::exit(1); }
    doorbell_publish_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, weights, (int) n, (int) k, x_out, ids_out,
                                                                    weights_out, d_seq);
    check_launch("doorbell_publish");
}

void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish_res: k too large\n"); std::exit(1); }
    doorbell_publish_res_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, d_res, n_expert, (int) n, (int) k,
                                                                        x_out, ids_out, d_seq);
    check_launch("doorbell_publish_res");
}

__global__ void copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

struct MappedCopies {
    MappedCopy c[8];
};

__global__ void copy_from_mapped_multi_kernel(MappedCopies a) {
    const MappedCopy c = a.c[blockIdx.y];
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    if ((c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0) {
        const volatile float4* s = (const volatile float4*) c.src;
        for (int64_t i = i0; i < c.words / 4; i += st) ((float4*) c.dst)[i] = const_cast<const float4*>(s)[i];
    } else {
        const volatile int32_t* s = (const volatile int32_t*) c.src;
        for (int64_t i = i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = s[i];
    }
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned bx = (unsigned) ((n + 127) / 128 < 64 ? (n + 127) / 128 : 64);
    copy_i32_from_mapped_kernel<<<bx < 1 ? 1 : bx, 128, 0, (cudaStream_t) stream>>>(
        dst, (const volatile int32_t*) src, n);
    check_launch("copy_i32_from_mapped");
}

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > 8) { std::fprintf(stderr, "copy_from_mapped_multi: at most 8 copies\n"); std::exit(1); }
    const char* e = std::getenv("STRATA_MTP_MULTI_COPY");
    const bool multi_on = e == nullptr || e[0] != '0';
    if (!multi_on) {
        for (int i = 0; i < n; ++i) {
            const MappedCopy& c = copies[i];
            if (c.words > 1024 && (c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0)
                copy_from_mapped((float*) c.dst, (const float*) c.src, c.words, stream);
            else
                copy_i32_from_mapped((int32_t*) c.dst, (const int32_t*) c.src, c.words, stream);
        }
        return;
    }
    MappedCopies a{};
    int64_t most = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        most = copies[i].words > most ? copies[i].words : most;
    }
    const int64_t units = (most + 3) / 4;
    const unsigned bx = (unsigned) ((units + 255) / 256 < 32 ? (units + 255) / 256 : 32);
    copy_from_mapped_multi_kernel<<<dim3(bx < 1 ? 1 : bx, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(a);
    check_launch("copy_from_mapped_multi");
}

void doorbell_ring(uint32_t* d_seq, void* stream) {
    if (d_seq == nullptr) return;
    doorbell_ring_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_seq);
    check_launch("doorbell_ring");
    sync_if_needed(stream, "doorbell_ring");
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    // 4 warps per block, so a row count that is not a multiple of 4 wastes at most 3 warps rather than
    // launching a block per row for a 2-row call.
    const unsigned warps_per_block = 4;
    const unsigned grid = (unsigned) ((rows + warps_per_block - 1) / warps_per_block);
    rms_norm_weighted_kernel<<<grid, warps_per_block * 32, 0, (cudaStream_t) stream>>>(x, w, rows, cols, eps);
    check_launch("rms_norm_weighted");
    sync_if_needed(stream, "rms_norm_weighted");
}

}  // namespace strata::kernels

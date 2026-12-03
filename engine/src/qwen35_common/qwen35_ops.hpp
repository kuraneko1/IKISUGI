#pragma once
// src/qwen35_common/qwen35_ops.hpp - host launchers of the trunk's elementwise and normalisation kernels, for the translation units
// that need one of them (a family's attention, an adapter).  The kernels are compiled once, in qwen35_trunk.cu.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace strata::qwen35_common::ops {

/// y[rows, n] = rmsnorm(x[rows, n]) * w[n]
void rms(cudaStream_t st, const float* x, const float* w, float* y, int n, int rows, float eps);
/// x += y, then h = rmsnorm(x) * w
void add_rms(cudaStream_t st, float* x, const float* y, const float* w, float* h, int n, int rows, float eps);
/// x[n] += y[n]
void add(cudaStream_t st, float* x, const float* y, int64_t n);
/// dst[n] = base[n] + gate[n] * delta[n]
void add_gated(cudaStream_t st, float* dst, const float* base, const float* gate, const float* delta, int n);
/// h[n] = silu(g[n]) * u[n]
void swiglu(cudaStream_t st, const float* g, const float* u, float* h, int64_t n);
/// y[n] = fp16(x[n])
void to_f16(cudaStream_t st, const float* x, __half* y, int64_t n);
/// y[rows, n_out] = x[rows, n_in] . W[n_out, n_in]^T (fp32)
void gemv_f32(cudaStream_t st, const float* W, const float* x, float* y, int n_in, int n_out, int rows);

/// The projections of a GQA attention layer made ready: Q-norm and K-norm, RoPE over the first n_rot dims at positions
/// *d_pos + t, the gate split off the Q projection ([q, gate] per head), K and V written to an FP16 KV cache [HKV, ctx, HD].
void attn_prep_f16(cudaStream_t st, const float* qg, const float* kx, const float* vx, const float* q_norm, const float* k_norm,
                   float* q, float* gate, __half* kc, __half* vc, int H, int HKV, int HD, int n_rot, const int32_t* d_pos,
                   int T, int ctx, float rope_base, float eps);
/// Row-wise exact log-softmax [rows, vocab] + optional top1 index per row.
void log_softmax_f32(cudaStream_t st, const float* logits, float* logp, int32_t* top1_out, int rows, int vocab);
/// Row-wise exact forward/reverse KL, top1 agreement, target NLLs, and special_id log-probs (8 floats/row).
void eval_kl_f32(cudaStream_t st, const float* lp_t, const float* lp_s, const int32_t* targets, int rows, int vocab,
                 int special_id, float* out_metrics);

}  // namespace strata::qwen35_common::ops

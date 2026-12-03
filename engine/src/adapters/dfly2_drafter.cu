// src/adapters/dfly2_drafter.cu - see dfly2_drafter.cuh.
#include "dfly2_drafter.cuh"

#include "../qwen35_common/qwen35_math.cuh"
#include "../qwen35_common/qwen35_model.hpp"
#include "../qwen35_common/qwen35_ops.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::adapters {

using namespace strata::qwen35_common;

// ---- kernels (exact match to src/qsa_dfly2/model.py)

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

// ---- loading

DFly2Drafter::~DFly2Drafter() {
    if (graph_bb) cudaGraphExecDestroy(graph_bb);
    if (graph_bb_vis) cudaGraphExecDestroy(graph_bb_vis);
    for (cudaGraphExec_t g : graph_slot) if (g) cudaGraphExecDestroy(g);
    for (void* p : allocs) cudaFree(p);
}

void* DFly2Drafter::dalloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        std::fprintf(stderr, "%s: DFly2 cudaMalloc failed (%zu bytes)\n", prog(), bytes);
        std::exit(1);
    }
    allocs.push_back(p);
    return p;
}

static std::vector<float> decode_f32(const SfTensor& t, const uint8_t* raw) {
    size_t n = 1;
    for (auto d : t.shape) n *= (size_t) d;
    std::vector<float> out(n);
    if (t.dtype == "F32") {
        std::memcpy(out.data(), raw, n * 4);
    } else if (t.dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) out[i] = strata::bf16_to_fp32(strata::read_u16(raw + 2 * i));
    } else if (t.dtype == "F16") {
        for (size_t i = 0; i < n; ++i) out[i] = strata::fp16_to_fp32(strata::read_u16(raw + 2 * i));
    } else {
        std::fprintf(stderr, "%s: unsupported safetensors dtype %s\n", prog(), t.dtype.c_str());
        std::exit(1);
    }
    return out;
}

const float* DFly2Drafter::upload_f32(const std::map<std::string, SfTensor>& ts, const std::vector<uint8_t>& buf,
                        const std::string& name, bool add_one) {
    auto it = ts.find(name);
    if (it == ts.end()) {
        std::fprintf(stderr, "%s: DFly2 missing tensor %s\n", prog(), name.c_str());
        std::exit(1);
    }
    std::vector<float> h = decode_f32(it->second, buf.data() + it->second.off_begin);
    if (add_one) {
        for (float& v : h) v += 1.0f;
    }
    float* d = (float*) dalloc(h.size() * 4);
    cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    return d;
}

const __half* DFly2Drafter::upload_f16(const std::map<std::string, SfTensor>& ts, const std::vector<uint8_t>& buf,
                         const std::string& name, uint64_t& vram_bytes) {
    auto it = ts.find(name);
    if (it == ts.end()) {
        std::fprintf(stderr, "%s: DFly2 missing tensor %s\n", prog(), name.c_str());
        std::exit(1);
    }
    const SfTensor& t = it->second;
    size_t n = 1;
    for (auto d : t.shape) n *= (size_t) d;
    const uint8_t* raw = buf.data() + t.off_begin;
    if (quant_mode == 12 && (n % 256 == 0)) {
        const size_t nsb = n / 256;
        const size_t qbytes = nsb * 144;
        std::vector<uint8_t> q(qbytes, 0);
        auto read_f = [&](size_t idx) -> float {
            if (t.dtype == "BF16") return strata::bf16_to_fp32(strata::read_u16(raw + 2 * idx));
            if (t.dtype == "F16") return strata::fp16_to_fp32(strata::read_u16(raw + 2 * idx));
            return ((const float*) raw)[idx];
        };
        for (size_t sb = 0; sb < nsb; ++sb) {
            float vals[256];
            const size_t base = sb * 256;
            for (int i = 0; i < 256; ++i) vals[i] = read_f(base + i);
            float sc_f[8], mn_f[8];
            float max_sc = 0.0f, max_mn = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float vmin = 0.0f, vmax = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    float v = vals[j * 32 + l];
                    if (v < vmin) vmin = v;
                    if (v > vmax) vmax = v;
                }
                sc_f[j] = (vmax - vmin) / 15.0f;
                mn_f[j] = -vmin;
                if (sc_f[j] > max_sc) max_sc = sc_f[j];
                if (mn_f[j] > max_mn) max_mn = mn_f[j];
            }
            const float d = max_sc / 63.0f;
            const float dmin = max_mn / 63.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const float inv_dm = (dmin > 0.0f) ? (1.0f / dmin) : 0.0f;
            uint8_t* dst = q.data() + sb * 144;
            const uint16_t d16 = __half_as_ushort(__float2half(d));
            const uint16_t dm16 = __half_as_ushort(__float2half(dmin));
            dst[0] = (uint8_t) (d16 & 0xFF); dst[1] = (uint8_t) (d16 >> 8);
            dst[2] = (uint8_t) (dm16 & 0xFF); dst[3] = (uint8_t) (dm16 >> 8);
            const float d_f16 = __half2float(__ushort_as_half(d16));
            const float dm_f16 = __half2float(__ushort_as_half(dm16));
            uint8_t sc_q[8], mn_q[8];
            uint8_t* scales = dst + 4;
            for (int j = 0; j < 8; ++j) {
                int sq = (int) lrintf(sc_f[j] * inv_d);
                int mq = (int) lrintf(mn_f[j] * inv_dm);
                if (sq < 0) sq = 0; else if (sq > 63) sq = 63;
                if (mq < 0) mq = 0; else if (mq > 63) mq = 63;
                sc_q[j] = (uint8_t) sq;
                mn_q[j] = (uint8_t) mq;
            }
            for (int j = 0; j < 4; ++j) {
                scales[j] = sc_q[j];
                scales[j + 4] = mn_q[j];
            }
            for (int j = 4; j < 8; ++j) {
                scales[j + 4] = (uint8_t) ((sc_q[j] & 0x0F) | ((mn_q[j] & 0x0F) << 4));
                scales[j - 4] |= (uint8_t) ((sc_q[j] >> 4) << 6);
                scales[j]     |= (uint8_t) ((mn_q[j] >> 4) << 6);
            }
            uint8_t* qs = dst + 16;
            for (int g = 0; g < 4; ++g) {
                const float d1 = d_f16 * (float) sc_q[2 * g];
                const float m1 = dm_f16 * (float) mn_q[2 * g];
                const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
                const float d2 = d_f16 * (float) sc_q[2 * g + 1];
                const float m2 = dm_f16 * (float) mn_q[2 * g + 1];
                const float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
                for (int l = 0; l < 32; ++l) {
                    int q0 = (int) lrintf((vals[g * 64 + l] + m1) * id1);
                    int q1 = (int) lrintf((vals[g * 64 + 32 + l] + m2) * id2);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    qs[g * 32 + l] = (uint8_t) ((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
        void* dev = dalloc(qbytes);
        cudaMemcpy(dev, q.data(), qbytes, cudaMemcpyHostToDevice);
        vram_bytes += qbytes;
        return (const __half*) dev;
    }
    if ((quant_mode == 8 || quant_mode == 2) && (n % 32 == 0)) {
        const size_t nb = n / 32;
        const size_t bbytes = (quant_mode == 2) ? 18 : 34;
        const size_t qbytes = nb * bbytes;
        std::vector<uint8_t> q(qbytes);
        for (size_t b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            float max_val = 0.0f;
            const size_t base = b * 32;
            if (t.dtype == "BF16") {
                for (int i = 0; i < 32; ++i) {
                    float v = strata::bf16_to_fp32(strata::read_u16(raw + 2 * (base + i)));
                    vals[i] = v;
                    float av = fabsf(v);
                    if (av > amax) { amax = av; max_val = v; }
                }
            } else if (t.dtype == "F16") {
                for (int i = 0; i < 32; ++i) {
                    float v = strata::fp16_to_fp32(strata::read_u16(raw + 2 * (base + i)));
                    vals[i] = v;
                    float av = fabsf(v);
                    if (av > amax) { amax = av; max_val = v; }
                }
            } else {
                const float* f = (const float*) raw;
                for (int i = 0; i < 32; ++i) {
                    float v = f[base + i];
                    vals[i] = v;
                    float av = fabsf(v);
                    if (av > amax) { amax = av; max_val = v; }
                }
            }
            uint8_t* dst = q.data() + b * bbytes;
            if (quant_mode == 2) {
                const float d = max_val / -8.0f;
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                const uint16_t d16 = __half_as_ushort(__float2half(d));
                dst[0] = (uint8_t) (d16 & 0xFF);
                dst[1] = (uint8_t) (d16 >> 8);
                for (int i = 0; i < 16; ++i) {
                    int x0 = (int) (vals[i] * id + 8.5f);
                    int x1 = (int) (vals[i + 16] * id + 8.5f);
                    if (x0 < 0) x0 = 0; else if (x0 > 15) x0 = 15;
                    if (x1 < 0) x1 = 0; else if (x1 > 15) x1 = 15;
                    dst[2 + i] = (uint8_t) ((x0 & 0x0F) | ((x1 & 0x0F) << 4));
                }
            } else {
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const uint16_t d16 = __half_as_ushort(__float2half(d));
                dst[0] = (uint8_t) (d16 & 0xFF);
                dst[1] = (uint8_t) (d16 >> 8);
                int8_t* qs = (int8_t*) (dst + 2);
                for (int i = 0; i < 32; ++i) {
                    int qi = (int) lrintf(vals[i] * inv_d);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    qs[i] = (int8_t) qi;
                }
            }
        }
        void* dev = dalloc(qbytes);
        cudaMemcpy(dev, q.data(), qbytes, cudaMemcpyHostToDevice);
        vram_bytes += qbytes;
        return (const __half*) dev;
    }
    if (quant_mode != 0) {
        std::fprintf(stderr, "%s: dfly2: unsupported quant_mode=%d or unaligned tensor n=%zu (refusing silent FP16 fallback)\n", prog(), quant_mode, n);
        std::abort();
    }
    std::vector<__half> h(n);
    if (t.dtype == "F16") {
        std::memcpy(h.data(), raw, n * 2);
    } else if (t.dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) h[i] = __float2half(strata::bf16_to_fp32(strata::read_u16(raw + 2 * i)));
    } else if (t.dtype == "F32") {
        const float* f = (const float*) raw;
        for (size_t i = 0; i < n; ++i) h[i] = __float2half(f[i]);
    }
    __half* d = (__half*) dalloc(n * 2);
    cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice);
    vram_bytes += n * 2;
    return d;
}

bool DFly2Drafter::load(const std::string& path, std::string& err, int qmode) {
    if (qmode != 0 && qmode != 2 && qmode != 8 && qmode != 12) {
        err = "unsupported DFly2 quant_mode=" + std::to_string(qmode) + " (supported: 0=FP16, 2=Q4_0, 8=Q8_0, 12=Q4_K)";
        return false;
    }
    quant_mode = qmode;
    std::vector<uint8_t> buf;
    std::map<std::string, SfTensor> ts;
    size_t data_base = 0;
    if (!parse_safetensors(path, buf, ts, data_base, err)) return false;

    uint64_t vb = 0;
    mask_emb = upload_f32(ts, buf, "mask_emb", false);
    has_inj = ts.count("inj_proj.weight") > 0;
    if (has_inj) {
        inj_norm_emb = upload_f32(ts, buf, "inj_norm_emb.weight", true);
        inj_norm_hid = upload_f32(ts, buf, "inj_norm_hid.weight", true);
        inj_proj = upload_f16(ts, buf, "inj_proj.weight", vb);
        inj_gate = upload_f32(ts, buf, "inj_gate", false);
    }

    for (int i = 0; i < 3; ++i) {
        std::string p = "layers." + std::to_string(i) + ".";
        DFly2LayerWeights& L = layers[i];
        L.in_norm = upload_f32(ts, buf, p + "input_layernorm.weight", true);
        L.post_norm = upload_f32(ts, buf, p + "post_attention_layernorm.weight", true);
        L.q_proj = upload_f16(ts, buf, p + "self_attn.q_proj.weight", vb);
        L.k_proj = upload_f16(ts, buf, p + "self_attn.k_proj.weight", vb);
        L.v_proj = upload_f16(ts, buf, p + "self_attn.v_proj.weight", vb);
        L.o_proj = upload_f16(ts, buf, p + "self_attn.o_proj.weight", vb);
        L.q_norm = upload_f32(ts, buf, p + "self_attn.q_norm.weight", true);
        L.k_norm = upload_f32(ts, buf, p + "self_attn.k_norm.weight", true);
        L.gate_proj = upload_f16(ts, buf, p + "mlp.gate_proj.weight", vb);
        L.up_proj = upload_f16(ts, buf, p + "mlp.up_proj.weight", vb);
        L.down_proj = upload_f16(ts, buf, p + "mlp.down_proj.weight", vb);
    }

    corr.present = ts.count("correction.swiglu_gate.weight") > 0;
    if (corr.present) {
        corr.norm_h = upload_f32(ts, buf, "correction.norm_h.weight", true);
        corr.norm_e = upload_f32(ts, buf, "correction.norm_e.weight", true);
        corr.swiglu_gate = upload_f16(ts, buf, "correction.swiglu_gate.weight", vb);
        corr.swiglu_up = upload_f16(ts, buf, "correction.swiglu_up.weight", vb);
        corr.swiglu_down = upload_f16(ts, buf, "correction.swiglu_down.weight", vb);
        corr.has_ctx_attn = ts.count("correction.q_proj.weight") > 0;
        if (corr.has_ctx_attn) {
            corr.q_proj = upload_f16(ts, buf, "correction.q_proj.weight", vb);
            corr.q_norm = upload_f32(ts, buf, "correction.q_norm.weight", true);
            corr.k_blk_proj = upload_f16(ts, buf, "correction.k_blk_proj.weight", vb);
            corr.v_blk_proj = upload_f16(ts, buf, "correction.v_blk_proj.weight", vb);
            corr.k_blk_norm = upload_f32(ts, buf, "correction.k_blk_norm.weight", true);
            corr.block_gate = upload_f32(ts, buf, "correction.block_gate.weight", false);
            corr.block_gate_bias = upload_f32(ts, buf, "correction.block_gate_bias", false);
            corr.o_proj = upload_f16(ts, buf, "correction.o_proj.weight", vb);
        }
    }

    // Allocate scratch buffers
    h_blk = (float*) dalloc((size_t) B * N * 4);
    h_norm = (float*) dalloc((size_t) B * N * 4);
    y = (float*) dalloc((size_t) B * N * 4);
    z_cat = (float*) dalloc((size_t) 2 * N * 4);
    qg = (float*) dalloc((size_t) B * H * 2 * HD * 4);
    kx = (float*) dalloc((size_t) B * HKV * HD * 4);
    vx = (float*) dalloc((size_t) B * HKV * HD * 4);
    q = (float*) dalloc((size_t) B * H * HD * 4);
    gate = (float*) dalloc((size_t) B * H * HD * 4);
    att = (float*) dalloc((size_t) B * H * HD * 4);
    k_blk = (float*) dalloc((size_t) B * HKV * HD * 4);
    v_blk = (float*) dalloc((size_t) B * HKV * HD * 4);
    k_pre = (float*) dalloc((size_t) B * HKV * HD * 4);
    v_pre = (float*) dalloc((size_t) B * HKV * HD * 4);
    ff_g = (float*) dalloc((size_t) B * FF * 4);
    ff_u = (float*) dalloc((size_t) B * FF * 4);
    ff_h = (float*) dalloc((size_t) B * FF * 4);
    corr_z = (float*) dalloc((size_t) 2 * N * 4);
    corr_g = (float*) dalloc((size_t) N * 4);
    corr_u = (float*) dalloc((size_t) N * 4);
    corr_h = (float*) dalloc((size_t) N * 4);
    corr_out = (float*) dalloc((size_t) N * 4);
    corr_q_raw = (float*) dalloc((size_t) H * HD * 4);
    corr_q = (float*) dalloc((size_t) H * HD * 4);
    corr_gate_lin = (float*) dalloc((size_t) H * 4);
    corr_att = (float*) dalloc((size_t) H * HD * 4);
    x16 = (__half*) dalloc((size_t) B * FF * 2);
    if (quant_mode != 0) {
        q8_buf = dalloc(strata::kernels::native_q8_1_bytes(FF, B));
        q8_il_buf = dalloc(strata::kernels::native_q8_1_il_bytes(FF, B));
    }
    d_anchor = (int32_t*) dalloc(sizeof(int32_t));

    loaded = true;
    const char* qstr = (quant_mode == 12) ? "Q4_K" : ((quant_mode == 2) ? "Q4_0" : ((quant_mode == 8) ? "Q8_0" : "FP16"));
    std::fprintf(stderr, "%s: loaded DFly2 drafter (%s, %.2f GiB %s, inj=%d, corr=%d, corr_ctx=%d)\n", prog(), path.c_str(), (double) vb / (1 << 30), qstr,
                 (int) has_inj, (int) corr.present, (int) corr.has_ctx_attn);
    return true;
}

// ---- products

// Y [rows, n_out] (f32) = X [rows, n_in] (f32 -> f16) @ W^T [n_out, n_in] (f16)
void DFly2Drafter::gemm_f16(cublasHandle_t blas, cudaStream_t st, const __half* W, const float* xin, float* out,
              int n_in, int n_out, int rows, bool reuse_in) {
    if (quant_mode != 0) {
        const bool use_il = (rows >= 2 && rows <= 8 && strata::kernels::native_mmvq_il_supported(quant_mode, rows, n_out));
        const bool same_in = (reuse_in && last_prep_ptr == xin && last_prep_elems == n_in * rows);
        if (!same_in) {
            strata::kernels::native_quantize_q8_1(xin, q8_buf, n_in * rows, 1, st);
            last_prep_ptr = xin;
            last_prep_elems = n_in * rows;
            last_prep_has_il = false;
        }
        if (use_il) {
            if (!last_prep_has_il) {
                strata::kernels::native_q8_1_interleave(q8_buf, q8_il_buf, n_in, rows, st);
                last_prep_has_il = true;
            }
            strata::kernels::native_mmvq_il(quant_mode, (const void*) W, q8_buf, q8_il_buf, out, n_in, n_out, rows, st);
        } else {
            strata::kernels::native_mmvq(quant_mode, (const void*) W, q8_buf, out, n_in, n_out, rows, st);
        }
        return;
    }
    if (!(reuse_in && last_prep_ptr == xin && last_prep_elems == n_in * rows)) {
        ops::to_f16(st, xin, x16, (int64_t) rows * n_in);
        last_prep_ptr = xin;
        last_prep_elems = n_in * rows;
    }
    const float one = 1.0f, zero = 0.0f;
    cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in,
                 &one, W, CUDA_R_16F, n_in, x16, CUDA_R_16F, n_in,
                 &zero, out, CUDA_R_32F, n_out,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// Fused SwiGLU(g, u) -> Q8_1 quant + MMVQ/MMVQ_IL down_proj (eliminates intermediate FP32 write+read when quantized)
void DFly2Drafter::swiglu_down_mm(cublasHandle_t blas, cudaStream_t st, const __half* W_down,
                    const float* g, const float* u, float* tmp_h, float* out,
                    int n_in, int n_out, int rows) {
    if (quant_mode != 0) {
        strata::kernels::native_swiglu_quantize_q8_1(g, u, q8_buf, n_in, rows, st);
        last_prep_ptr = nullptr;
        last_prep_elems = 0;
        last_prep_has_il = false;
        const bool use_il = (rows >= 2 && rows <= 8 && strata::kernels::native_mmvq_il_supported(quant_mode, rows, n_out));
        if (use_il) {
            strata::kernels::native_q8_1_interleave(q8_buf, q8_il_buf, n_in, rows, st);
            strata::kernels::native_mmvq_il(quant_mode, (const void*) W_down, q8_buf, q8_il_buf, out, n_in, n_out, rows, st);
        } else {
            strata::kernels::native_mmvq(quant_mode, (const void*) W_down, q8_buf, out, n_in, n_out, rows, st);
        }
        return;
    }
    ops::swiglu(st, g, u, tmp_h, (int64_t) rows * n_in);
    gemm_f16(blas, st, W_down, tmp_h, out, n_in, n_out, rows);
}

// ---- the drafter

void DFly2Drafter::backbone_body(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, const float* d_anchor_emb,
                                 const float* d_last_hidden, const float* d_vis_c1_emb) {
    last_prep_ptr = nullptr;
    last_prep_elems = 0;
    last_prep_has_il = false;
    // Slot 0: anchor_emb + inj_gate * inj_proj([norm(anchor_emb); norm(last_hidden)])
    if (has_inj && d_last_hidden != nullptr) {
        ops::rms(st, d_anchor_emb, inj_norm_emb, z_cat, N, 1, eps);
        ops::rms(st, d_last_hidden, inj_norm_hid, z_cat + N, N, 1, eps);
        gemm_f16(blas, st, inj_proj, z_cat, y, 2 * N, N, 1);
        ops::add_gated(st, h_blk, d_anchor_emb, inj_gate, y, N);
    } else {
        cudaMemcpyAsync(h_blk, d_anchor_emb, (size_t) N * 4, cudaMemcpyDeviceToDevice, st);
    }
    // Slots 1..5: mask_emb[0..4]; a visible first draft takes slot 1
    if (d_vis_c1_emb != nullptr) {
        cudaMemcpyAsync(h_blk + N, d_vis_c1_emb, (size_t) N * 4, cudaMemcpyDeviceToDevice, st);
        if (gamma > 1) {
            cudaMemcpyAsync(h_blk + 2 * N, mask_emb + N, (size_t) (gamma - 1) * N * 4, cudaMemcpyDeviceToDevice, st);
        }
    } else {
        cudaMemcpyAsync(h_blk + N, mask_emb, (size_t) gamma * N * 4, cudaMemcpyDeviceToDevice, st);
    }

    const float scale = 1.0f / sqrtf((float) HD);
    for (int i = 0; i < 3; ++i) {
        const DFly2LayerWeights& L = layers[i];
        ops::rms(st, h_blk, L.in_norm, h_norm, N, B, eps);
        gemm_f16(blas, st, L.q_proj, h_norm, qg, N, H * 2 * HD, B);
        gemm_f16(blas, st, L.k_proj, h_norm, kx, N, HKV * HD, B, true);
        gemm_f16(blas, st, L.v_proj, h_norm, vx, N, HKV * HD, B, true);

        k_dfly2_prep_qkv_blk<<<dim3(H + HKV, B), kThreads, 0, st>>>(
            qg, kx, vx, L.q_norm, L.k_norm, q, gate, k_blk, v_blk,
            H, HKV, HD, n_rot, 0, rope_base, eps, d_anchor);

        ctx.block_attn(blas, st, i, d_anchor, q, gate, k_blk, v_blk, B, scale, att);

        gemm_f16(blas, st, L.o_proj, att, y, H * HD, N, B);
        ops::add_rms(st, h_blk, y, L.post_norm, h_norm, N, B, eps);

        gemm_f16(blas, st, L.gate_proj, h_norm, ff_g, N, FF, B);
        gemm_f16(blas, st, L.up_proj, h_norm, ff_u, N, FF, B, true);
        swiglu_down_mm(blas, st, L.down_proj, ff_g, ff_u, ff_h, y, FF, N, B);
        ops::add(st, h_blk, y, (int64_t) B * N);
    }

    // Precompute IntraBlockCorrection k_pre, v_pre once from h_blk
    if (corr.present && corr.has_ctx_attn) {
        gemm_f16(blas, st, corr.k_blk_proj, h_blk, kx, N, HKV * HD, B);
        gemm_f16(blas, st, corr.v_blk_proj, h_blk, v_pre, N, HKV * HD, B, true);
        k_dfly2_norm_rope<<<dim3(HKV, B), kThreads, 0, st>>>(
            kx, corr.k_blk_norm, k_pre, HKV, HD, n_rot, 0, rope_base, eps, d_anchor, 0);
    }
}

void DFly2Drafter::slot_body(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, int slot_idx, const float* d_prev_emb) {
    last_prep_ptr = nullptr;
    last_prep_elems = 0;
    last_prep_has_il = false;
    const float* h_k = h_blk + (size_t) slot_idx * N;
    ops::rms(st, h_k, corr.norm_h, corr_z, N, 1, eps);
    ops::rms(st, d_prev_emb, corr.norm_e, corr_z + N, N, 1, eps);

    gemm_f16(blas, st, corr.swiglu_gate, corr_z, corr_g, 2 * N, N, 1);
    gemm_f16(blas, st, corr.swiglu_up, corr_z, corr_u, 2 * N, N, 1, true);
    if (corr.has_ctx_attn) {
        gemm_f16(blas, st, corr.q_proj, corr_z, corr_q_raw, 2 * N, H * HD, 1, true);
    }
    swiglu_down_mm(blas, st, corr.swiglu_down, corr_g, corr_u, corr_h, corr_out, N, N, 1);
    ops::add(st, corr_out, h_k, N);

    if (corr.has_ctx_attn) {
        const float scale = 1.0f / sqrtf((float) HD);
        k_dfly2_norm_rope<<<dim3(H, 1), kThreads, 0, st>>>(
            corr_q_raw, corr.q_norm, corr_q, H, HD, n_rot, 0, rope_base, eps, d_anchor, slot_idx);

        ops::gemv_f32(st, corr.block_gate, corr_z, corr_gate_lin, 2 * N, H, 1);

        ctx.slot_attn(blas, st, slot_idx, d_anchor, corr_q, k_pre, v_pre, corr_gate_lin, corr.block_gate_bias, 16, scale, corr_att);

        gemm_f16(blas, st, corr.o_proj, corr_att, y, H * HD, N, 1);
        ops::add(st, corr_out, y, N);
    }
}

/// Runs `body`, or replays its capture.
template <typename Body>
void DFly2Drafter::launch(cudaStream_t st, cudaGraphExec_t& graph, bool capturable, const char* what, Body&& body) {
    if (!use_graph || quant_mode == 0 || !capturable) {
        body();
        return;
    }
    if (!graph) {
        const auto ck = [&](cudaError_t e, const char* step) {
            if (e == cudaSuccess) return;
            std::fprintf(stderr, "%s: DFly2 %s %s failed: %s\n", prog(), what, step, cudaGetErrorString(e));
            std::exit(1);
        };
        cudaGraph_t g = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "BeginCapture");
        body();
        ck(cudaStreamEndCapture(st, &g), "EndCapture");
        const cudaError_t e = cudaGraphInstantiate(&graph, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        ck(e, "Instantiate");
    }
    cudaGraphLaunch(graph, st);
}

void DFly2Drafter::forward_backbone(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, const float* d_anchor_emb,
                                    const float* d_last_hidden, int anchor, const float* d_vis_c1_emb) {
    const int32_t a_val = (int32_t) anchor;
    cudaMemcpyAsync(d_anchor, &a_val, sizeof(int32_t), cudaMemcpyHostToDevice, st);
    ctx.begin(st, anchor);
    launch(st, d_vis_c1_emb ? graph_bb_vis : graph_bb, ctx.block_capturable() && d_last_hidden != nullptr, "backbone",
           [&] { backbone_body(blas, st, ctx, d_anchor_emb, d_last_hidden, d_vis_c1_emb); });
}

const float* DFly2Drafter::refine_slot(cublasHandle_t blas, cudaStream_t st, DFly2Context& ctx, int slot_idx, const float* d_prev_emb) {
    if (!corr.present) return h_blk + (size_t) slot_idx * N;
    cudaGraphExec_t none = nullptr;
    const bool in_range = slot_idx >= 0 && slot_idx < 8;
    launch(st, in_range ? graph_slot[slot_idx] : none, in_range && ctx.slot_capturable(), "slot",
           [&] { slot_body(blas, st, ctx, slot_idx, d_prev_emb); });
    return corr_out;
}

}  // namespace strata::adapters

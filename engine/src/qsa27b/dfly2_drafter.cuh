#pragma once
// Direct .safetensors loader & FP16 TensorCore runtime for GQA-adapted DFly2 (3 layers + IntraBlockCorrection).
// Exact mathematical parity with src/qsa_dfly2/model.py (ZeroCenteredRMSNorm +1 baked on upload).

#include "qsa27b_kernels.cuh"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/artifact/dequant.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace strata::qsa27b {

struct SfTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off_begin = 0;
    size_t off_end = 0;
};

// Minimal zero-dependency .safetensors header parser
static bool parse_safetensors(const std::string& path, std::vector<uint8_t>& file_buf,
                              std::map<std::string, SfTensor>& out, size_t& data_base, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { err = "cannot open " + path; return false; }
    const size_t fsize = (size_t) ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (fsize < 16) { err = "file too small"; return false; }
    uint64_t hlen = 0;
    ifs.read((char*) &hlen, 8);
    if (8 + hlen > fsize) { err = "invalid safetensors header_len"; return false; }
    std::string hdr(hlen, '\0');
    ifs.read(hdr.data(), (std::streamsize) hlen);
    data_base = 8 + (size_t) hlen;

    file_buf.resize(fsize - data_base);
    ifs.read((char*) file_buf.data(), (std::streamsize) file_buf.size());

    // Simple JSON object parser for safetensors header
    size_t p = 0;
    auto skip_ws = [&]() { while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\n' || hdr[p] == '\r' || hdr[p] == '\t')) ++p; };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (p >= hdr.size() || hdr[p] != '"') return "";
        ++p;
        std::string s;
        while (p < hdr.size() && hdr[p] != '"') {
            if (hdr[p] == '\\' && p + 1 < hdr.size()) ++p;
            s.push_back(hdr[p++]);
        }
        if (p < hdr.size()) ++p;
        return s;
    };
    auto parse_int = [&]() -> int64_t {
        skip_ws();
        int64_t v = 0;
        while (p < hdr.size() && hdr[p] >= '0' && hdr[p] <= '9') { v = v * 10 + (hdr[p++] - '0'); }
        return v;
    };
    auto skip_val = [&]() {
        skip_ws();
        if (p >= hdr.size()) return;
        if (hdr[p] == '"') { parse_str(); return; }
        if (hdr[p] == '{' || hdr[p] == '[') {
            int depth = 0;
            bool in_s = false;
            do {
                if (hdr[p] == '"' && (p == 0 || hdr[p - 1] != '\\')) in_s = !in_s;
                else if (!in_s && (hdr[p] == '{' || hdr[p] == '[')) ++depth;
                else if (!in_s && (hdr[p] == '}' || hdr[p] == ']')) --depth;
                ++p;
            } while (p < hdr.size() && depth > 0);
            return;
        }
        while (p < hdr.size() && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']') ++p;
    };

    skip_ws();
    if (p >= hdr.size() || hdr[p] != '{') { err = "bad JSON"; return false; }
    ++p;
    while (p < hdr.size()) {
        skip_ws();
        if (hdr[p] == '}') break;
        std::string key = parse_str();
        skip_ws();
        if (p < hdr.size() && hdr[p] == ':') ++p;
        if (key == "__metadata__") {
            skip_val();
        } else {
            skip_ws();
            if (p >= hdr.size() || hdr[p] != '{') { err = "expected obj for " + key; return false; }
            ++p;
            SfTensor t;
            while (p < hdr.size()) {
                skip_ws();
                if (hdr[p] == '}') { ++p; break; }
                std::string fk = parse_str();
                skip_ws();
                if (p < hdr.size() && hdr[p] == ':') ++p;
                if (fk == "dtype") {
                    t.dtype = parse_str();
                } else if (fk == "shape") {
                    skip_ws(); ++p; // '['
                    while (p < hdr.size()) {
                        skip_ws();
                        if (hdr[p] == ']') { ++p; break; }
                        t.shape.push_back(parse_int());
                        skip_ws();
                        if (p < hdr.size() && hdr[p] == ',') ++p;
                    }
                } else if (fk == "data_offsets") {
                    skip_ws(); ++p; // '['
                    t.off_begin = (size_t) parse_int();
                    skip_ws(); if (p < hdr.size() && hdr[p] == ',') ++p;
                    t.off_end = (size_t) parse_int();
                    skip_ws(); if (p < hdr.size() && hdr[p] == ']') ++p;
                } else {
                    skip_val();
                }
                skip_ws();
                if (p < hdr.size() && hdr[p] == ',') ++p;
            }
            out[key] = std::move(t);
        }
        skip_ws();
        if (p < hdr.size() && hdr[p] == ',') ++p;
    }
    return true;
}

struct DFly2LayerWeights {
    const float* in_norm = nullptr;      // [N] f32 (+1 baked)
    const float* post_norm = nullptr;    // [N] f32 (+1 baked)
    const __half* q_proj = nullptr;      // [2*H*HD, N] f16
    const __half* k_proj = nullptr;      // [HKV*HD, N] f16
    const __half* v_proj = nullptr;      // [HKV*HD, N] f16
    const __half* o_proj = nullptr;      // [N, H*HD] f16
    const float* q_norm = nullptr;       // [HD] f32 (+1 baked)
    const float* k_norm = nullptr;       // [HD] f32 (+1 baked)
    const __half* gate_proj = nullptr;   // [FF, N] f16
    const __half* up_proj = nullptr;     // [FF, N] f16
    const __half* down_proj = nullptr;   // [N, FF] f16
};

struct DFly2CorrWeights {
    bool present = false;
    bool has_ctx_attn = false;
    const float* norm_h = nullptr;        // [N] f32 (+1 baked)
    const float* norm_e = nullptr;        // [N] f32 (+1 baked)
    const __half* swiglu_gate = nullptr;  // [N, 2N] f16
    const __half* swiglu_up = nullptr;    // [N, 2N] f16
    const __half* swiglu_down = nullptr;  // [N, N] f16
    const __half* q_proj = nullptr;       // [H*HD, 2N] f16
    const float* q_norm = nullptr;        // [HD] f32 (+1 baked)
    const __half* k_blk_proj = nullptr;   // [HKV*HD, N] f16
    const __half* v_blk_proj = nullptr;   // [HKV*HD, N] f16
    const float* k_blk_norm = nullptr;    // [HD] f32 (+1 baked)
    const float* block_gate = nullptr;    // [H, 2N] f32
    const float* block_gate_bias = nullptr; // [H, 16] f32
    const __half* o_proj = nullptr;       // [N, H*HD] f16
};

struct DFly2Runtime {
    bool loaded = false;
    int N = 5120, FF = 17408, H = 24, HKV = 4, HD = 256, n_rot = 64, gamma = 5, B = 6;
    float eps = 1e-6f, rope_base = 1e7f;
    YarnParams yarn{};

    const float* mask_emb = nullptr;       // [gamma, N] f32
    bool has_inj = false;
    const float* inj_norm_emb = nullptr;   // [N] f32 (+1 baked)
    const float* inj_norm_hid = nullptr;   // [N] f32 (+1 baked)
    const __half* inj_proj = nullptr;      // [N, 2N] f16
    const float* inj_gate = nullptr;       // [N] f32

    DFly2LayerWeights layers[3];
    DFly2CorrWeights corr;

    // Scratch buffers
    float *h_blk = nullptr, *h_norm = nullptr, *y = nullptr;
    float *z_cat = nullptr;  // [2N]
    float *qg = nullptr, *kx = nullptr, *vx = nullptr, *q = nullptr, *gate = nullptr, *att = nullptr;
    float *k_blk = nullptr, *v_blk = nullptr;
    float *k_pre = nullptr, *v_pre = nullptr;
    float *ff_g = nullptr, *ff_u = nullptr, *ff_h = nullptr;
    float *corr_z = nullptr, *corr_g = nullptr, *corr_u = nullptr, *corr_h = nullptr, *corr_out = nullptr;
    float *corr_q_raw = nullptr, *corr_q = nullptr, *corr_gate_lin = nullptr, *corr_att = nullptr;
    float *pacc = nullptr, *pm = nullptr, *pl = nullptr;
    // MLA KV Share scratch (Milestone 14-3)
    float *mla_q_rope = nullptr, *mla_q_lat = nullptr, *mla_pacc = nullptr, *mla_lse = nullptr, *mla_ctx = nullptr;
    __half *mla_q_nope_f16 = nullptr, *mla_out_lat_f16 = nullptr;
    int mla_max_rank = strata::qsa27b::kMlaRank;
    __half* x16 = nullptr;
    void* q8_buf = nullptr;
    bool use_q8 = false;

    std::vector<void*> allocs;

    ~DFly2Runtime() {
        for (void* p : allocs) cudaFree(p);
    }

    void* dalloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            std::fprintf(stderr, "strata-qsa27b: DFly2 cudaMalloc failed (%zu bytes)\n", bytes);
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
            std::fprintf(stderr, "strata-qsa27b: unsupported safetensors dtype %s\n", t.dtype.c_str());
            std::exit(1);
        }
        return out;
    }

    const float* upload_f32(const std::map<std::string, SfTensor>& ts, const std::vector<uint8_t>& buf,
                            const std::string& name, bool add_one = false) {
        auto it = ts.find(name);
        if (it == ts.end()) {
            std::fprintf(stderr, "strata-qsa27b: DFly2 missing tensor %s\n", name.c_str());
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

    const __half* upload_f16(const std::map<std::string, SfTensor>& ts, const std::vector<uint8_t>& buf,
                             const std::string& name, uint64_t& vram_bytes) {
        auto it = ts.find(name);
        if (it == ts.end()) {
            std::fprintf(stderr, "strata-qsa27b: DFly2 missing tensor %s\n", name.c_str());
            std::exit(1);
        }
        const SfTensor& t = it->second;
        size_t n = 1;
        for (auto d : t.shape) n *= (size_t) d;
        const uint8_t* raw = buf.data() + t.off_begin;
        if (use_q8 && (n % 32 == 0)) {
            const size_t nb = n / 32;
            const size_t qbytes = nb * 34;
            std::vector<uint8_t> q(qbytes);
            for (size_t b = 0; b < nb; ++b) {
                float vals[32];
                float amax = 0.0f;
                const size_t base = b * 32;
                if (t.dtype == "BF16") {
                    for (int i = 0; i < 32; ++i) {
                        float v = strata::bf16_to_fp32(strata::read_u16(raw + 2 * (base + i)));
                        vals[i] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                } else if (t.dtype == "F16") {
                    for (int i = 0; i < 32; ++i) {
                        float v = strata::fp16_to_fp32(strata::read_u16(raw + 2 * (base + i)));
                        vals[i] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                } else {
                    const float* f = (const float*) raw;
                    for (int i = 0; i < 32; ++i) {
                        float v = f[base + i];
                        vals[i] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                }
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const uint16_t d16 = __half_as_ushort(__float2half(d));
                uint8_t* dst = q.data() + b * 34;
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
            void* dev = dalloc(qbytes);
            cudaMemcpy(dev, q.data(), qbytes, cudaMemcpyHostToDevice);
            vram_bytes += qbytes;
            return (const __half*) dev;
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

    bool load(const std::string& path, std::string& err, bool quant_q8 = false,
              int max_mla_rank = strata::qsa27b::kMlaRank) {
        use_q8 = quant_q8;
        mla_max_rank = max_mla_rank > 0 ? max_mla_rank : strata::qsa27b::kMlaRank;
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
        pacc = (float*) dalloc((size_t) B * H * kQsaAttnSplits * HD * 4);
        pm = (float*) dalloc((size_t) B * H * kQsaAttnSplits * 4);
        pl = (float*) dalloc((size_t) B * H * kQsaAttnSplits * 4);
        mla_q_rope      = (float*) dalloc((size_t) B * H * n_rot * 4);
        mla_q_nope_f16  = (__half*) dalloc((size_t) B * H * (HD - n_rot) * 2);
        mla_q_lat       = (float*) dalloc((size_t) B * H * mla_max_rank * 4);
        mla_pacc        = (float*) dalloc((size_t) B * H * kQsaAttnSplits * mla_max_rank * 4);
        mla_out_lat_f16 = (__half*) dalloc((size_t) B * H * mla_max_rank * 2);
        mla_lse         = (float*) dalloc((size_t) B * H * 4);
        mla_ctx         = (float*) dalloc((size_t) B * H * HD * 4);
        x16 = (__half*) dalloc((size_t) B * FF * 2);
        if (use_q8) {
            q8_buf = dalloc(strata::kernels::native_q8_1_bytes(FF, B));
        }

        loaded = true;
        std::fprintf(stderr, "strata-qsa27b: loaded DFly2 drafter (%s, %.2f GiB %s, inj=%d, corr=%d, corr_ctx=%d)\n",
                     path.c_str(), (double) vb / (1 << 30), use_q8 ? "Q8_0" : "FP16",
                     (int) has_inj, (int) corr.present, (int) corr.has_ctx_attn);
        return true;
    }

    // Y [rows, n_out] (f32) = X [rows, n_in] (f32 -> f16) @ W^T [n_out, n_in] (f16)
    const float* last_prep_ptr = nullptr;
    int last_prep_elems = 0;

    void gemm_f16(cublasHandle_t blas, cudaStream_t st, const __half* W, const float* xin, float* out,
                  int n_in, int n_out, int rows, bool reuse_in = false) {
        if (use_q8) {
            if (!(reuse_in && last_prep_ptr == xin && last_prep_elems == n_in * rows)) {
                strata::kernels::native_quantize_q8_1(xin, q8_buf, n_in * rows, 1, st);
                last_prep_ptr = xin;
                last_prep_elems = n_in * rows;
            }
            strata::kernels::native_mmvq(8, (const void*) W, q8_buf, out, n_in, n_out, rows, st);
            return;
        }
        if (!(reuse_in && last_prep_ptr == xin && last_prep_elems == n_in * rows)) {
            k_to_f16<<<grid1((int64_t) rows * n_in), kThreads, 0, st>>>(xin, x16, (int64_t) rows * n_in);
            last_prep_ptr = xin;
            last_prep_elems = n_in * rows;
        }
        const float one = 1.0f, zero = 0.0f;
        cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in,
                     &one, W, CUDA_R_16F, n_in, x16, CUDA_R_16F, n_in,
                     &zero, out, CUDA_R_32F, n_out,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    // Run 3-layer parallel backbone + precompute IntraBlockCorrection k_pre/v_pre.
    // Returns backbone hidden states in h_blk [B=6, N].
    void forward_backbone(cublasHandle_t blas, cudaStream_t st,
                          const float* d_anchor_emb, const float* d_last_hidden,
                          __half* const kc_paired[3], __half* const vc_paired[3],
                          int32_t* const snap_top[3], const int32_t snap_nsel[3],
                          int anchor, int ctx) {
        // Slot 0: anchor_emb + inj_gate * inj_proj([norm(anchor_emb); norm(last_hidden)])
        if (has_inj && d_last_hidden != nullptr) {
            k_rms<<<1, kThreads, 0, st>>>(d_anchor_emb, inj_norm_emb, z_cat, N, eps);
            k_rms<<<1, kThreads, 0, st>>>(d_last_hidden, inj_norm_hid, z_cat + N, N, eps);
            gemm_f16(blas, st, inj_proj, z_cat, y, 2 * N, N, 1);
            k_add_gated<<<grid1(N), kThreads, 0, st>>>(h_blk, d_anchor_emb, inj_gate, y, N);
        } else {
            cudaMemcpyAsync(h_blk, d_anchor_emb, (size_t) N * 4, cudaMemcpyDeviceToDevice, st);
        }
        // Slots 1..5: mask_emb[0..4]
        cudaMemcpyAsync(h_blk + N, mask_emb, (size_t) gamma * N * 4, cudaMemcpyDeviceToDevice, st);

        const float scale = 1.0f / sqrtf((float) HD);
        for (int i = 0; i < 3; ++i) {
            const DFly2LayerWeights& L = layers[i];
            k_rms<<<B, kThreads, 0, st>>>(h_blk, L.in_norm, h_norm, N, eps);
            gemm_f16(blas, st, L.q_proj, h_norm, qg, N, H * 2 * HD, B);
            gemm_f16(blas, st, L.k_proj, h_norm, kx, N, HKV * HD, B, true);
            gemm_f16(blas, st, L.v_proj, h_norm, vx, N, HKV * HD, B, true);

            k_dfly2_prep_qkv_blk<<<dim3(H + HKV, B), kThreads, 0, st>>>(
                qg, kx, vx, L.q_norm, L.k_norm, q, gate, k_blk, v_blk,
                H, HKV, HD, n_rot, anchor, rope_base, eps, yarn);

            k_dfly2_block_attn_part_f16<<<dim3(kQsaAttnSplits, H * B), HD, 0, st>>>(
                q, kc_paired[i], vc_paired[i], snap_top[i], snap_nsel[i], anchor,
                k_blk, v_blk, B, pacc, pm, pl, H, HKV, ctx, scale);
            k_qsa_sparse_attn_merge_f16<<<H * B, HD, 0, st>>>(pacc, pm, pl, gate, att);

            gemm_f16(blas, st, L.o_proj, att, y, H * HD, N, B);
            k_add_rms<<<B, kThreads, 0, st>>>(h_blk, y, L.post_norm, h_norm, N, eps);

            gemm_f16(blas, st, L.gate_proj, h_norm, ff_g, N, FF, B);
            gemm_f16(blas, st, L.up_proj, h_norm, ff_u, N, FF, B, true);
            k_swiglu<<<grid1((int64_t) B * FF), kThreads, 0, st>>>(ff_g, ff_u, ff_h, (int64_t) B * FF);
            gemm_f16(blas, st, L.down_proj, ff_h, y, FF, N, B);
            k_add<<<grid1((int64_t) B * N), kThreads, 0, st>>>(h_blk, y, (int64_t) B * N);
        }

        // Precompute IntraBlockCorrection k_pre, v_pre once from h_blk
        if (corr.present && corr.has_ctx_attn) {
            gemm_f16(blas, st, corr.k_blk_proj, h_blk, kx, N, HKV * HD, B);
            gemm_f16(blas, st, corr.v_blk_proj, h_blk, v_pre, N, HKV * HD, B, true);
            k_dfly2_norm_rope<<<dim3(HKV, B), kThreads, 0, st>>>(
                kx, corr.k_blk_norm, k_pre, HKV, HD, n_rot, anchor, rope_base, eps, yarn);
        }
    }

    // Refine single draft slot k (1 <= slot_idx <= gamma) -> writes [N] to corr_out.
    const float* refine_slot(cublasHandle_t blas, cudaStream_t st,
                             int slot_idx, const float* d_prev_emb,
                             __half* kc_l59, __half* vc_l59,
                             int32_t* snap_top_l59, int32_t snap_nsel_l59,
                             int anchor, int ctx) {
        const float* h_k = h_blk + (size_t) slot_idx * N;
        if (!corr.present) return h_k;

        k_rms<<<1, kThreads, 0, st>>>(h_k, corr.norm_h, corr_z, N, eps);
        k_rms<<<1, kThreads, 0, st>>>(d_prev_emb, corr.norm_e, corr_z + N, N, eps);

        gemm_f16(blas, st, corr.swiglu_gate, corr_z, corr_g, 2 * N, N, 1);
        gemm_f16(blas, st, corr.swiglu_up, corr_z, corr_u, 2 * N, N, 1, true);
        k_swiglu<<<grid1(N), kThreads, 0, st>>>(corr_g, corr_u, corr_h, N);
        gemm_f16(blas, st, corr.swiglu_down, corr_h, corr_out, N, N, 1);
        k_add<<<grid1(N), kThreads, 0, st>>>(corr_out, h_k, N);

        if (corr.has_ctx_attn) {
            const float scale = 1.0f / sqrtf((float) HD);
            gemm_f16(blas, st, corr.q_proj, corr_z, corr_q_raw, 2 * N, H * HD, 1, true);
            k_dfly2_norm_rope<<<dim3(H, 1), kThreads, 0, st>>>(
                corr_q_raw, corr.q_norm, corr_q, H, HD, n_rot, anchor + slot_idx, rope_base, eps, yarn);

            k_gemv_f32<<<dim3(rows8(H), 1), kThreads, 0, st>>>(corr.block_gate, corr_z, corr_gate_lin, 2 * N, H);

            k_dfly2_corr_ctx_part_f16<<<dim3(kQsaAttnSplits, H), HD, 0, st>>>(
                corr_q, kc_l59, vc_l59, snap_top_l59, snap_nsel_l59, anchor,
                pacc, pm, pl, H, HKV, ctx, scale);
            k_dfly2_corr_merge_pre<<<H, HD, 0, st>>>(
                pacc, pm, pl, corr_q, k_pre, v_pre, corr_gate_lin, corr.block_gate_bias, 16,
                slot_idx, H, HKV, scale, corr_att);

            gemm_f16(blas, st, corr.o_proj, corr_att, y, H * HD, N, 1);
            k_add<<<grid1(N), kThreads, 0, st>>>(corr_out, y, N);
        }
        return corr_out;
    }

    // Milestone 14-3: MLA KV Share backbone (2-part LSE merge with target compressed KV)
    void forward_backbone_mla(cublasHandle_t blas, cudaStream_t st,
                              const float* d_anchor_emb, const float* d_last_hidden,
                              uint8_t* const c_kv_paired[3], uint8_t* const kr_paired[3],
                              float* const ir_paired[3],
                              const __half* const w_kb_paired[3], const __half* const w_vb_paired[3],
                              const int paired_ranks[3],
                              int32_t* const snap_top[3], const int32_t snap_nsel[3],
                              int anchor, int ctx, bool kv_q8, bool krope_q8) {
        if (has_inj && d_last_hidden != nullptr) {
            k_rms<<<1, kThreads, 0, st>>>(d_anchor_emb, inj_norm_emb, z_cat, N, eps);
            k_rms<<<1, kThreads, 0, st>>>(d_last_hidden, inj_norm_hid, z_cat + N, N, eps);
            gemm_f16(blas, st, inj_proj, z_cat, y, 2 * N, N, 1);
            k_add_gated<<<grid1(N), kThreads, 0, st>>>(h_blk, d_anchor_emb, inj_gate, y, N);
        } else {
            cudaMemcpyAsync(h_blk, d_anchor_emb, (size_t) N * 4, cudaMemcpyDeviceToDevice, st);
        }
        cudaMemcpyAsync(h_blk + N, mask_emb, (size_t) gamma * N * 4, cudaMemcpyDeviceToDevice, st);

        const float scale = 1.0f / sqrtf((float) HD);
        const int G = H / HKV;
        const int nope_dim = HD - n_rot;
        const float one = 1.0f, zero = 0.0f;
        for (int i = 0; i < 3; ++i) {
            const DFly2LayerWeights& L = layers[i];
            k_rms<<<B, kThreads, 0, st>>>(h_blk, L.in_norm, h_norm, N, eps);
            gemm_f16(blas, st, L.q_proj, h_norm, qg, N, H * 2 * HD, B);
            gemm_f16(blas, st, L.k_proj, h_norm, kx, N, HKV * HD, B);
            gemm_f16(blas, st, L.v_proj, h_norm, vx, N, HKV * HD, B);

            k_dfly2_prep_qkv_blk<<<dim3(H + HKV, B), kThreads, 0, st>>>(
                qg, kx, vx, L.q_norm, L.k_norm, q, gate, k_blk, v_blk,
                H, HKV, HD, n_rot, anchor, rope_base, eps, yarn);

            // 1. Pack Q -> Absorb via target w_kb_paired[i]
            const int R = paired_ranks[i];
            k_dfly2_mla_pack_q<<<dim3(H, B), HD, 0, st>>>(q, mla_q_rope, mla_q_nope_f16, H, HKV, HD, n_rot, B);
            cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, R, G * B, nope_dim,
                &one, w_kb_paired[i], CUDA_R_16F, nope_dim, (long long) R * nope_dim,
                mla_q_nope_f16, CUDA_R_16F, nope_dim, (long long) (G * B) * nope_dim,
                &zero, mla_q_lat, CUDA_R_32F, R, (long long) (G * B) * R,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // 2. Context-only Split-K MLA attention -> out_lat + lse_ctx
            k_dfly2_mla_ctx_part<<<dim3(kQsaAttnSplits, H * B), R, 0, st>>>(
                mla_q_rope, mla_q_lat, c_kv_paired[i], kr_paired[i], ir_paired[i],
                snap_top[i], snap_nsel[i], anchor, B, mla_pacc, pm, pl, H, HKV, ctx, scale, kv_q8, krope_q8, R);
            k_dfly2_mla_ctx_merge_lse<<<H * B, R, 0, st>>>(
                mla_pacc, pm, pl, mla_out_lat_f16, mla_lse, H, HKV, B, R);

            // 3. Reconstruct 256-dim context values via target w_vb_paired[i], then 2-part LSE merge with k_blk/v_blk
            cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, HD, G * B, R,
                &one, w_vb_paired[i], CUDA_R_16F, R, (long long) HD * R,
                mla_out_lat_f16, CUDA_R_16F, R, (long long) (G * B) * R,
                &zero, mla_ctx, CUDA_R_32F, HD, (long long) (G * B) * HD,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_dfly2_mla_lse_merge_blk_gate<<<dim3(H, B), HD, 0, st>>>(
                mla_ctx, mla_lse, q, k_blk, v_blk, gate, att, H, HKV, B, scale);

            gemm_f16(blas, st, L.o_proj, att, y, H * HD, N, B);
            k_add_rms<<<B, kThreads, 0, st>>>(h_blk, y, L.post_norm, h_norm, N, eps);

            gemm_f16(blas, st, L.gate_proj, h_norm, ff_g, N, FF, B);
            gemm_f16(blas, st, L.up_proj, h_norm, ff_u, N, FF, B);
            k_swiglu<<<grid1((int64_t) B * FF), kThreads, 0, st>>>(ff_g, ff_u, ff_h, (int64_t) B * FF);
            gemm_f16(blas, st, L.down_proj, ff_h, y, FF, N, B);
            k_add<<<grid1((int64_t) B * N), kThreads, 0, st>>>(h_blk, y, (int64_t) B * N);
        }

        if (corr.present && corr.has_ctx_attn) {
            gemm_f16(blas, st, corr.k_blk_proj, h_blk, kx, N, HKV * HD, B);
            gemm_f16(blas, st, corr.v_blk_proj, h_blk, v_pre, N, HKV * HD, B);
            k_dfly2_norm_rope<<<dim3(HKV, B), kThreads, 0, st>>>(
                kx, corr.k_blk_norm, k_pre, HKV, HD, n_rot, anchor, rope_base, eps, yarn);
        }
    }

    // Milestone 14-3: MLA KV Share IntraBlockCorrection (Layer 59, independent softmax + tanh gate add)
    const float* refine_slot_mla(cublasHandle_t blas, cudaStream_t st,
                                 int slot_idx, const float* d_prev_emb,
                                 uint8_t* c_kv_l59, uint8_t* kr_l59, float* ir_l59,
                                 const __half* w_kb_l59, const __half* w_vb_l59,
                                 int rank_l59,
                                 int32_t* snap_top_l59, int32_t snap_nsel_l59,
                                 int anchor, int ctx, bool kv_q8, bool krope_q8) {
        const float* h_k = h_blk + (size_t) slot_idx * N;
        if (!corr.present) return h_k;

        k_rms<<<1, kThreads, 0, st>>>(h_k, corr.norm_h, corr_z, N, eps);
        k_rms<<<1, kThreads, 0, st>>>(d_prev_emb, corr.norm_e, corr_z + N, N, eps);

        gemm_f16(blas, st, corr.swiglu_gate, corr_z, corr_g, 2 * N, N, 1);
        gemm_f16(blas, st, corr.swiglu_up, corr_z, corr_u, 2 * N, N, 1);
        k_swiglu<<<grid1(N), kThreads, 0, st>>>(corr_g, corr_u, corr_h, N);
        gemm_f16(blas, st, corr.swiglu_down, corr_h, corr_out, N, N, 1);
        k_add<<<grid1(N), kThreads, 0, st>>>(corr_out, h_k, N);

        if (corr.has_ctx_attn) {
            const float scale = 1.0f / sqrtf((float) HD);
            const int G = H / HKV;
            const int nope_dim = HD - n_rot;
            const float one = 1.0f, zero = 0.0f;

            gemm_f16(blas, st, corr.q_proj, corr_z, corr_q_raw, 2 * N, H * HD, 1);
            k_dfly2_norm_rope<<<dim3(H, 1), kThreads, 0, st>>>(
                corr_q_raw, corr.q_norm, corr_q, H, HD, n_rot, anchor + slot_idx, rope_base, eps, yarn);
            k_gemv_f32<<<dim3(rows8(H), 1), kThreads, 0, st>>>(corr.block_gate, corr_z, corr_gate_lin, 2 * N, H);

            k_dfly2_mla_pack_q<<<dim3(H, 1), HD, 0, st>>>(corr_q, mla_q_rope, mla_q_nope_f16, H, HKV, HD, n_rot, 1);
            cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, rank_l59, G, nope_dim,
                &one, w_kb_l59, CUDA_R_16F, nope_dim, (long long) rank_l59 * nope_dim,
                mla_q_nope_f16, CUDA_R_16F, nope_dim, (long long) G * nope_dim,
                &zero, mla_q_lat, CUDA_R_32F, rank_l59, (long long) G * rank_l59,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_dfly2_mla_ctx_part<<<dim3(kQsaAttnSplits, H), rank_l59, 0, st>>>(
                mla_q_rope, mla_q_lat, c_kv_l59, kr_l59, ir_l59,
                snap_top_l59, snap_nsel_l59, anchor, 1, mla_pacc, pm, pl, H, HKV, ctx, scale, kv_q8, krope_q8, rank_l59);
            k_dfly2_mla_ctx_merge_lse<<<H, rank_l59, 0, st>>>(
                mla_pacc, pm, pl, mla_out_lat_f16, nullptr, H, HKV, 1, rank_l59);

            cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, HD, G, rank_l59,
                &one, w_vb_l59, CUDA_R_16F, rank_l59, (long long) HD * rank_l59,
                mla_out_lat_f16, CUDA_R_16F, rank_l59, (long long) G * rank_l59,
                &zero, mla_ctx, CUDA_R_32F, HD, (long long) G * HD,
                HKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_dfly2_mla_corr_add_pre<<<H, HD, 0, st>>>(
                mla_ctx, corr_q, k_pre, v_pre, corr_gate_lin, corr.block_gate_bias, 16,
                slot_idx, H, HKV, scale, corr_att);

            gemm_f16(blas, st, corr.o_proj, corr_att, y, H * HD, N, 1);
            k_add<<<grid1(N), kThreads, 0, st>>>(corr_out, y, N);
        }
        return corr_out;
    }

};

}  // namespace strata::qsa27b

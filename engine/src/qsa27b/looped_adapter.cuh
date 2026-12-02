#pragma once
// Drop-in Looped-Qwen3.8-27B (v3.1) gated_workspace adapter + CUDA kernels for strata-qsa27b.
// Supports runtime-switchable latent depth T in 1..4, per-pass & remaining-pass conditioning,
// GGUF GDN V-head permutation handling, and LoopCD-Hidden residual extrapolation.

#include "dfly2_drafter.cuh"
#include "qsa27b_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace strata::qsa27b {

// ---------- Looped Adapter Kernels (FP32, CUDA-Graph Capture-Safe) ----------

// z[t, k] = gate[k] * dot(A[k, :], x[t, :])  where A is [r, n_in], x is [T, n_in], r <= 64
__global__ void k_lora_a_gate(
    const float* __restrict__ A,
    const float* __restrict__ x,
    const float* __restrict__ gate,
    float* __restrict__ z,
    int n_in, int r) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.x * 8 + warp;
    if (k >= r) return;
    const int t = blockIdx.y;
    const float* ar = A + (size_t) k * n_in;
    const float* xr = x + (size_t) t * n_in;
    float acc = 0.0f;
    if ((n_in & 3) == 0 && ((((uintptr_t) ar | (uintptr_t) xr) & 15u) == 0)) {
        const float4* a4 = (const float4*) ar;
        const float4* x4 = (const float4*) xr;
        const int n4 = n_in >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 a = a4[i];
            const float4 b = x4[i];
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) acc = fmaf(ar[i], xr[i], acc);
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) z[(size_t) t * r + k] = acc * gate[k];
}

// Multiply z[T, r] columns by gate[r] after cublasSgemm for T > gemm_t
__global__ void k_lora_scale_cols(float* __restrict__ z, const float* __restrict__ gate, int r, int T) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (int64_t) T * r) {
        z[idx] *= gate[idx % r];
    }
}

// out[t, o] += dot(B[o, :], z[t, :])  where B is [n_out, r], z is [T, r]
__global__ void k_lora_b_add(
    const float* __restrict__ B,
    const float* __restrict__ z,
    float* __restrict__ out,
    int n_out, int r) {
    __shared__ float sz[64];
    const int t = blockIdx.y;
    const float* zt = z + (size_t) t * r;
    if (threadIdx.x < r) sz[threadIdx.x] = zt[threadIdx.x];
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const float* br = B + (size_t) o * r;
    float acc = 0.0f;
    for (int k = 0; k < r; ++k) acc = fmaf(br[k], sz[k], acc);
    out[(size_t) t * n_out + o] += acc;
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

// ---------- Host Loader & Folded Adapter State ----------

struct LoopConfigJson {
    int core_start = 24;
    int core_end = 40;
    float lora_alpha = 32.0f;
    int coda_lora_layers = 12;
    int T_max = 4;
};

struct LoopLoraMat {
    const float* a = nullptr;     // [r, n_in] FP32
    const float* b = nullptr;     // [n_out, r] FP32
    const float* gate[4] = {};    // per extra pass p_slot (0..T-2), or [0] for static coda
    int n_in = 0;
    int n_out = 0;
    int r = 0;
    bool active = false;
};

struct LoopLayerLoras {
    LoopLoraMat gdn_qkv, gdn_a, gdn_b, gdn_out;
    LoopLoraMat attn_q, attn_k, attn_v, attn_o;
    LoopLoraMat mlp_up, mlp_down;
};

struct LoopWorkspaceEntry {
    const float* norm_s = nullptr;  // [N]
    const float* norm_a = nullptr;  // [N]
    const float* entry_a = nullptr; // [128, 2*N]
    const float* entry_b = nullptr; // [N, 128]
    const float* gs_eff[4] = {};    // [N] per extra pass p_slot
    const float* gm_eff[4] = {};    // [N] per extra pass p_slot
};

struct LoopCrossPassMixer {
    const float* norm = nullptr;    // [N]
    const float* mix_a = nullptr;   // [128, N]
    const float* mix_b = nullptr;   // [N, 128]
    const float* g_eff[4] = {};     // [N] per extra pass p_slot
    const float* dk_eff[4] = {};    // [N] per extra pass p_slot
};

struct LoopAdapter {
    static constexpr int kMaxPasses = 4;

    bool loaded = false;
    int num_passes = 1;
    int core_start = 24;
    int core_end = 40;
    int coda_lora_layers = 12;
    int max_slot = 2;
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;
    bool cd_ref_first = false;

    LoopWorkspaceEntry entry;
    std::vector<LoopCrossPassMixer> mixers;
    std::vector<LoopLayerLoras> core_loras;
    std::vector<LoopLayerLoras> coda_loras;

    // Virtual cache slot layout: pass 0 stays 0..n_gdn-1 / 0..n_qsa-1 (keeps DFly2 indices 12..14 intact)
    int n_base_gdn = 0;
    int n_base_qsa = 0;
    int n_core_gdn = 0;
    int n_core_qsa = 0;
    int n_gdn_slots = 0;
    int n_qsa_slots = 0;
    std::vector<int> core_gdn_local;    // size (core_end - core_start), -1 if QSA
    std::vector<int> core_qsa_local;    // size (core_end - core_start), -1 if GDN
    std::vector<int> gdn_slot_to_layer; // size n_gdn_slots
    std::vector<int> qsa_slot_to_layer; // size n_qsa_slots

    std::vector<void*> device_allocs;

    ~LoopAdapter() {
        for (void* p : device_allocs) cudaFree(p);
    }

    int core_len() const { return core_end - core_start; }

    int core_gdn_slot(int lid, int pass) const {
        if (pass == 0) return -1; // caller uses physical L.gdn_idx
        const int loc = core_gdn_local[(size_t) (lid - core_start)];
        return n_base_gdn + (pass - 1) * n_core_gdn + loc;
    }

    int core_qsa_slot(int lid, int pass) const {
        if (pass == 0) return -1; // caller uses physical L.qsa_idx
        const int loc = core_qsa_local[(size_t) (lid - core_start)];
        return n_base_qsa + (pass - 1) * n_core_qsa + loc;
    }

    float* upload_vec(const float* src, size_t n, std::string& err) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
            err = "cudaMalloc failed in LoopAdapter (" + std::to_string(n * sizeof(float)) + " bytes)";
            return nullptr;
        }
        device_allocs.push_back(p);
        if (cudaMemcpy(p, src, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cudaMemcpy failed in LoopAdapter";
            return nullptr;
        }
        return (float*) p;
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

    template <typename IsQsaFn>
    bool load(
        const std::string& ckpt_path,
        const std::string& cfg_path_in,
        int T,
        float omega,
        bool ref_first,
        int n_layers, int N, int FF, int H, int HKV, int HD, int HK, int HV, int Sdim, int C,
        int n_base_gdn_in, int n_base_qsa_in,
        IsQsaFn is_qsa_layer,
        std::string& err) {
        if (T < 1 || T > kMaxPasses) {
            err = "invalid --loop-passes " + std::to_string(T) + " (must be 1.." + std::to_string(kMaxPasses) + ")";
            return false;
        }
        LoopConfigJson cfg;
        std::string cfg_path = cfg_path_in;
        if (cfg_path.empty()) {
            const size_t dot = ckpt_path.rfind('.');
            if (dot != std::string::npos) {
                std::string cand = ckpt_path.substr(0, dot) + ".json";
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
        cd_omega = omega;
        cd_ref_first = ref_first;
        n_base_gdn = n_base_gdn_in;
        n_base_qsa = n_base_qsa_in;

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
        if (!parse_safetensors(ckpt_path, fbuf, tmap, data_base, err)) return false;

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
                    !(entry.entry_a = upload_vec(ea.data(), ea.size(), err)) ||
                    !(entry.entry_b = upload_vec(eb.data(), eb.size(), err))) return false;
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

        // 2. Helper to parse & upload Core or Coda LoRA
        auto load_lora = [&](const std::string& pfx, bool is_core, int n_in, int n_out,
                             PermKind pk_a, PermKind pk_b, LoopLoraMat& dst) -> bool {
            std::vector<float> a, b, pd, rd;
            std::vector<int64_t> sh_a, sh_b, sh_pd, sh_rd;
            if (!extract_f32(tmap, fbuf, pfx + ".lora_a", used, a, &sh_a, err) ||
                !extract_f32(tmap, fbuf, pfx + ".lora_b", used, b, &sh_b, err)) {
                return false;
            }
            if (sh_a.size() != 2 || sh_b.size() != 2 || sh_a[1] != n_in || sh_b[0] != n_out || sh_a[0] != sh_b[1]) {
                err = "LoRA shape mismatch at " + pfx + " expected (" + std::to_string(n_out) + "," + std::to_string(n_in) + ")";
                return false;
            }
            const int r = (int) sh_a[0];
            if (r > 64) {
                err = "LoRA rank > 64 not supported at " + pfx + ": " + std::to_string(r);
                return false;
            }
            if (is_core) {
                if (!extract_f32(tmap, fbuf, pfx + ".pass_delta", used, pd, &sh_pd, err) ||
                    !extract_f32(tmap, fbuf, pfx + ".rem_delta", used, rd, &sh_rd, err)) {
                    return false;
                }
            }
            if (T <= 1) return true;

            permute_lora_host(a, r, n_in, pk_a);
            permute_lora_host(b, n_out, r, pk_b);

            dst.n_in = n_in;
            dst.n_out = n_out;
            dst.r = r;
            dst.active = true;
            if (!(dst.a = upload_vec(a.data(), a.size(), err)) ||
                !(dst.b = upload_vec(b.data(), b.size(), err))) return false;

            const float scale = (r > 0 && lora_alpha > 0.0f) ? (lora_alpha / (float) r) : (r > 0 ? 1.0f : 0.0f);
            if (is_core) {
                const int ns_slots = (int) sh_pd[0];
                std::vector<float> gv((size_t) r);
                for (int p = 1; p < T; ++p) {
                    const int p_slot = p - 1;
                    const int pi = std::max(0, std::min(p_slot, std::min(ns_slots - 1, max_slot)));
                    const int ri = std::max(0, std::min(T - 1 - p, std::min(ns_slots - 1, max_slot)));
                    for (int k = 0; k < r; ++k) {
                        gv[(size_t) k] = (1.0f + pd[(size_t) pi * r + k] + rd[(size_t) ri * r + k]) * scale;
                    }
                    if (!(dst.gate[p_slot] = upload_vec(gv.data(), r, err))) return false;
                }
            } else {
                std::vector<float> gv((size_t) r, scale);
                if (!(dst.gate[0] = upload_vec(gv.data(), r, err))) return false;
            }
            return true;
        };

        auto load_layer_loras = [&](int lid, const std::string& pfx, bool is_core, LoopLayerLoras& ll) -> bool {
            if (!is_qsa_layer(lid)) {
                if (!load_lora(pfx + ".linear_attn.in_proj_qkv", is_core, N, C, PERM_NONE, PERM_ROWS_GDN_QKV, ll.gdn_qkv) ||
                    !load_lora(pfx + ".linear_attn.in_proj_a",   is_core, N, HV, PERM_NONE, PERM_ROWS_HV, ll.gdn_a) ||
                    !load_lora(pfx + ".linear_attn.in_proj_b",   is_core, N, HV, PERM_NONE, PERM_ROWS_HV, ll.gdn_b) ||
                    !load_lora(pfx + ".linear_attn.out_proj",    is_core, HV * Sdim, N, PERM_COLS_GDN_OUT, PERM_NONE, ll.gdn_out)) {
                    return false;
                }
            } else {
                if (!load_lora(pfx + ".self_attn.q_proj", is_core, N, H * HD * 2, PERM_NONE, PERM_NONE, ll.attn_q) ||
                    !load_lora(pfx + ".self_attn.k_proj", is_core, N, HKV * HD,  PERM_NONE, PERM_NONE, ll.attn_k) ||
                    !load_lora(pfx + ".self_attn.v_proj", is_core, N, HKV * HD,  PERM_NONE, PERM_NONE, ll.attn_v) ||
                    !load_lora(pfx + ".self_attn.o_proj", is_core, H * HD, N,    PERM_NONE, PERM_NONE, ll.attn_o)) {
                    return false;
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
                    !(mx.mix_a = upload_vec(ma.data(), ma.size(), err)) ||
                    !(mx.mix_b = upload_vec(mb.data(), mb.size(), err))) return false;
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
        core_qsa_local.assign((size_t) clen, -1);
        std::vector<int> core_gdn_layers, core_qsa_layers;
        for (int i = 0; i < clen; ++i) {
            const int lid = core_start + i;
            if (is_qsa_layer(lid)) {
                core_qsa_local[(size_t) i] = (int) core_qsa_layers.size();
                core_qsa_layers.push_back(lid);
            } else {
                core_gdn_local[(size_t) i] = (int) core_gdn_layers.size();
                core_gdn_layers.push_back(lid);
            }
        }
        n_core_gdn = (int) core_gdn_layers.size();
        n_core_qsa = (int) core_qsa_layers.size();
        n_gdn_slots = n_base_gdn + (T - 1) * n_core_gdn;
        n_qsa_slots = n_base_qsa + (T - 1) * n_core_qsa;

        gdn_slot_to_layer.resize((size_t) n_gdn_slots);
        qsa_slot_to_layer.resize((size_t) n_qsa_slots);
        int gi = 0, qi = 0;
        for (int lid = 0; lid < n_layers; ++lid) {
            if (is_qsa_layer(lid)) qsa_slot_to_layer[(size_t) qi++] = lid;
            else                   gdn_slot_to_layer[(size_t) gi++] = lid;
        }
        for (int p = 1; p < T; ++p) {
            for (int c = 0; c < n_core_gdn; ++c) {
                gdn_slot_to_layer[(size_t) (n_base_gdn + (p - 1) * n_core_gdn + c)] = core_gdn_layers[(size_t) c];
            }
            for (int c = 0; c < n_core_qsa; ++c) {
                qsa_slot_to_layer[(size_t) (n_base_qsa + (p - 1) * n_core_qsa + c)] = core_qsa_layers[(size_t) c];
            }
        }

        loaded = true;
        std::fprintf(stderr, "strata-qsa27b: Looped adapter loaded (%zu/%zu tensors, core=[%d,%d), coda_loras=%d, T=%d, cd_omega=%.3f ref=%s, gdn_slots=%d, qsa_slots=%d, alpha=%.1f)\n",
                     used.size(), tmap.size(), core_start, core_end, coda_lora_layers, num_passes,
                     cd_omega, cd_ref_first ? "first" : "prev", n_gdn_slots, n_qsa_slots, lora_alpha);
        return true;
    }
};

} // namespace strata::qsa27b

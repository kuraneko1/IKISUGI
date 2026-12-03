#pragma once
// src/adapters/looped_adapter.cuh - Looped-Qwen3.8-27B (v3.1, gated_workspace), a drop-in adapter for the qwen35 engines.
// Supports runtime-switchable latent depth T in 1..4, per-pass & remaining-pass conditioning,
// GGUF GDN V-head permutation handling, pre-folded GDN alpha/beta effective weights,
// coalesced FP16 multi-token LoRA / fused SwiGLU / fused Mixer kernels, and LoopCD-Hidden extrapolation.
//
// It knows the trunk (../qwen35_common/) and nothing of what a full-attention layer computes: the attention sees it as LayerPatch
// additions to its projections and as KV slots.  Not loaded: no allocation, no launch, TrunkEngine::plan stays nullptr.
// The kernels are compiled once, in looped_adapter.cu.
#include "../qwen35_common/qwen35_driver.hpp"
#include "../qwen35_common/qwen35_trunk.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace strata::adapters {

/// --loop-adapter and what goes with it.
struct LoopOptions {
    std::string path;
    std::string config;
    int passes = -1;             // -1: 3 when an adapter is given
    float cd_omega = 0.0f;
    bool cd_ref_first = false;
    bool skip_prefill = false;   // prompts run a single pass; its state is copied to the other passes' slots
    bool transfer_k_rope = false; // slice exact K_rope rows from attn_k LoRA for absorbed latent attention

    /// Takes `a` when it is one of the adapter's options.
    bool parse(const std::string& a, qwen35_common::Args& args);
    /// Why the files cannot be used, or "" (host only: before the model is loaded).
    std::string check_files() const;
};

// ---------- Host Loader & Folded Adapter State ----------

struct LoopConfigJson {
    int core_start = 24;
    int core_end = 40;
    float lora_alpha = 32.0f;
    int coda_lora_layers = 12;
    int T_max = 4;
};

struct LoopLoraMat {
    const __half* a = nullptr;    // [r, n_in] FP16
    const __half* b_t = nullptr;  // [r, n_out] FP16 transposed from [n_out, r]
    const float* gate[4] = {};    // [r] FP32 per extra pass p_slot (0..T-2), or [0] for static coda
    int n_in = 0;
    int n_out = 0;
    int r = 0;
    bool active = false;
};

struct LoopLayerLoras {
    LoopLoraMat gdn_qkv, gdn_out;
    const float* alpha_eff[4] = {}; // [HV, N] FP32 pre-folded W_alpha + LoRA per slot
    const float* beta_eff[4] = {};  // [HV, N] FP32 pre-folded W_beta  + LoRA per slot
    LoopLoraMat attn_q, attn_k, attn_v, attn_o, attn_k_rope;
    LoopLoraMat mlp_up, mlp_down;
};

struct LoopWorkspaceEntry {
    const float* norm_s = nullptr;  // [N]
    const float* norm_a = nullptr;  // [N]
    const __half* entry_a = nullptr;   // [128, 2*N] FP16
    const __half* entry_b_t = nullptr; // [128, N] FP16 transposed from [N, 128]
    const float* gs_eff[4] = {};    // [N] per extra pass p_slot
    const float* gm_eff[4] = {};    // [N] per extra pass p_slot
};

struct LoopCrossPassMixer {
    const float* norm = nullptr;    // [N]
    const __half* mix_a = nullptr;    // [128, N] FP16
    const __half* mix_b_t = nullptr;  // [128, N] FP16 transposed from [N, 128]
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

    // Slot layout: pass 0 keeps the layers' own slots (0..n_gdn-1, 0..n_attn-1); the extra passes come behind them
    int n_base_gdn = 0;
    int n_base_attn = 0;
    int n_core_gdn = 0;
    int n_core_attn = 0;
    int n_gdn_slots = 0;
    int n_attn_slots = 0;
    std::vector<int> core_gdn_local;    // size (core_end - core_start), -1 for a full-attention layer
    std::vector<int> core_attn_local;    // size (core_end - core_start), -1 for a gated-delta-net layer
    std::vector<int> gdn_slot_to_layer; // size n_gdn_slots
    std::vector<int> attn_slot_to_layer; // size n_attn_slots

    std::vector<void*> device_allocs;

    LoopAdapter() = default;
    LoopAdapter(const LoopAdapter&) = delete;
    LoopAdapter& operator=(const LoopAdapter&) = delete;
    ~LoopAdapter();

    int core_len() const { return core_end - core_start; }

    int core_gdn_slot(int lid, int pass) const {
        if (pass == 0) return -1; // caller uses physical Layer::gdn_idx
        const int loc = core_gdn_local[(size_t) (lid - core_start)];
        return n_base_gdn + (pass - 1) * n_core_gdn + loc;
    }

    int core_attn_slot(int lid, int pass) const {
        if (pass == 0) return -1; // caller uses physical Layer::attn_idx
        const int loc = core_attn_local[(size_t) (lid - core_start)];
        return n_base_attn + (pass - 1) * n_core_attn + loc;
    }

    /// Reads the checkpoint and uploads the folded adapter for `o.passes` passes over model `m` (whose GDN weights are on the GPU).
    bool load(const qwen35_common::TrunkModel& m, const LoopOptions& o, std::string& err);

private:
    float* alloc_vec(size_t n, std::string& err);
    float* upload_vec(const float* src, size_t n, std::string& err);
    __half* upload_f16(const float* src, size_t n, std::string& err);
    __half* upload_f16_transposed(const float* src, int rows, int cols, std::string& err);
};

/// The adapter running: the pass plan of a TrunkEngine.
class LoopedPlan : public qwen35_common::PassPlan {
public:
    using Engine = qwen35_common::TrunkEngine;
    LoopAdapter ad;

    /// Loads the adapter named by `o` and, when it makes more than one pass, sets it as the engine's plan.  Before Engine::init.
    bool attach(Engine& e, const qwen35_common::TrunkModel& m, const LoopOptions& o, std::string& err);

    int gdn_slots() const override { return ad.n_gdn_slots; }
    int attn_slots() const override { return ad.n_attn_slots; }
    int gdn_layer_for_slot(int s) const override { return ad.gdn_slot_to_layer[(size_t) s]; }
    int attn_layer_for_slot(int s) const override { return ad.attn_slot_to_layer[(size_t) s]; }
    void alloc(Engine& e) override;
    void run_layers(Engine& e, const qwen35_common::ForwardArgs& a) override;
    void sync_prefill_state(Engine& e, int p0, int p1) override;
    double verify_cost_scale() const override { return 1.0 + 0.30 * (double) (ad.num_passes - 1); }

private:
    friend class LoopPatch;
    void workspace_entry(Engine& e, int p_slot, int T);
    void cross_pass_mixer(Engine& e, int p_slot, int step_idx, int T, const float* y_add);

    float *anchor = nullptr, *m0 = nullptr, *m_prev = nullptr, *m_penult = nullptr;
    float *cat = nullptr, *shat = nullptr, *tmp128 = nullptr, *delta = nullptr;
    float *lora_z = nullptr;
    __half *lora_z16 = nullptr;
};

}  // namespace strata::adapters

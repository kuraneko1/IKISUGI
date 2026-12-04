// include/strata/core/geometries/qwen4_35b_a3b.hpp - Qwen4-35B-A3B (qwen4exp):
// hidden 2048, 40 layers (30 GDN + 10 QSA), 16:2 attn heads, 32 GDN value heads (state 128, 16 key heads),
// 256 routed experts top-8 + 1 shared expert (ff 512), hyper-connections count 4 low-rank 256, PLE on layer 2.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b_a3b";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    return g;
}();

}  // namespace strata::core

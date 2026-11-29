# GigaChat4 Complete Kernel Telemetry Baseline (Phase 32, Commit bd32478d8)

- **Date**: 2026-11-30 | **GPU**: Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.9)
- **Reproducible Query**: `--bench-ctx 10240 --max-context 16384 --kv-q8 --no-mtp` (MTP=OFF, temp=0 greedy argmax)
- **Production CUDA-Graph Wall Time**: Prefill `10,240 tok` = `2,529.4 ms` (`4,048.4 tok/s`), Decode `64 tok` = `538.8 ms` (`118.79 tok/s`, `8.42 ms/tok`)

## 1. Prefill (10,240 tok, `pf_chunk=5120`) — 61 unique kernels, 10,777 launches, 2499.33 ms GPU

| # | Calls | Total (ms) | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|:---|
| 1 | 416 | 470.838 | 1131.8 | 18.84% | `k_flash_mla_sparse_wmma_q8` |
| 2 | 62 | 400.791 | 6464.4 | 16.04% | `k_moe_prefill_gu_swiglu_hmma_q4k` |
| 3 | 214 | 309.518 | 1446.3 | 12.38% | `cutlass::Kernel2<cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8>` |
| 4 | 48 | 244.686 | 5097.6 | 9.79% | `k_gdn_step_multi_4col_f32` |
| 5 | 30 | 195.022 | 6500.7 | 7.80% | `k_moe_prefill_down_hmma<int=14>` |
| 6 | 32 | 130.569 | 4080.3 | 5.22% | `k_moe_prefill_down_hmma<int=12>` |
| 7 | 416 | 129.860 | 312.2 | 5.20% | `k_flash_indexer_wmma_f16` |
| 8 | 520 | 88.864 | 170.9 | 3.56% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 9 | 288 | 59.193 | 205.5 | 2.37% | `k_gated_norm_apply_batch_f32` |
| 10 | 204 | 51.301 | 251.5 | 2.05% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 11 | 304 | 43.486 | 143.0 | 1.74% | `k_rmsnorm_batch_f32` |
| 12 | 1,022 | 36.241 | 35.5 | 1.45% | `k_f32_to_f16` |
| 13 | 382 | 31.727 | 83.1 | 1.27% | `volta_s884gemm_128x128_ldg8_f2f_tn` |
| 14 | 78 | 24.273 | 311.2 | 0.97% | `volta_s884gemm_fp16_256x128_ldg8_tn` |
| 15 | 1,248 | 21.906 | 17.6 | 0.88% | `k_radix2k_hist_batch` |
| 16 | 48 | 20.862 | 434.6 | 0.83% | `k_ssm_conv1d_silu_batch_par_f32` |
| 17 | 56 | 19.835 | 354.2 | 0.79% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=14, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 18 | 256 | 17.150 | 67.0 | 0.69% | `volta_sgemm_128x32_tn` |
| 19 | 32 | 14.915 | 466.1 | 0.60% | `volta_s884gemm_fp16_64x128_ldg8_tn` |
| 20 | 126 | 13.649 | 108.3 | 0.55% | `[CUDA memcpy DtoD]` |
| 21 | 32 | 13.325 | 416.4 | 0.53% | `k_transpose_th_to_ht_f32_to_f16` |
| 22 | 64 | 12.785 | 199.8 | 0.51% | `k_rope_yarn_batch_f32` |
| 23 | 48 | 12.782 | 266.3 | 0.51% | `k_mul_sigmoid_scale_f32` |
| 24 | 16 | 12.731 | 795.7 | 0.51% | `k_concat_qcur_ht_to_th_f32` |
| 25 | 48 | 12.465 | 259.7 | 0.50% | `k_rmsnorm_heads_f32` |
| 26 | 48 | 12.436 | 259.1 | 0.50% | `k_gdn_qk_l2norm_batch_f32` |
| 27 | 62 | 11.695 | 188.6 | 0.47% | `k_moe_group_tokens_gpu` |
| 28 | 176 | 9.929 | 56.4 | 0.40% | `volta_s884gemm_fp16_64x64_ldg8_nn` |
| 29 | 1,248 | 9.037 | 7.2 | 0.36% | `k_radix2k_pick_batch` |
| 30 | 256 | 8.079 | 31.6 | 0.32% | `k_dequant_kv_q8_to_f16` |
| 31 | 62 | 7.740 | 124.8 | 0.31% | `k_moe_sigmoid_topk_batch_f32` |
| 32 | 112 | 6.922 | 61.8 | 0.28% | `volta_s884gemm_fp16_128x128_ldg8_tn` |
| 33 | 128 | 5.617 | 43.9 | 0.22% | `cutlass::Kernel2<cutlass_70_wmma_tensorop_s161616gemm_f16_32x32_64x2_tn_align8>` |
| 34 | 256 | 4.893 | 19.1 | 0.20% | `k_mla_softmax_to_f16_fast` |
| 35 | 16 | 4.468 | 279.3 | 0.18% | `k_split_q_mla_batch_f32` |
| 36 | 64 | 4.162 | 65.0 | 0.17% | `k_swiglu_clamp_f32` |
| 37 | 16 | 4.153 | 259.5 | 0.17% | `k_vb_gate_ht_to_th_f32` |
| 38 | 80 | 3.453 | 43.2 | 0.14% | `volta_s884gemm_fp16_128x256_ldg8_tn` |
| 39 | 416 | 3.201 | 7.7 | 0.13% | `k_radix2k_emit_gt_batch` |
| 40 | 416 | 2.772 | 6.7 | 0.11% | `k_radix2k_emit_eq_batch` |
| 41 | 16 | 2.353 | 147.0 | 0.09% | `k_store_kv_batch_q8` |
| 42 | 56 | 1.987 | 35.5 | 0.08% | `volta_s884gemm_fp16_128x64_ldg8_nn` |
| 43 | 62 | 1.494 | 24.1 | 0.06% | `k_moe_build_tiles_bm64` |
| 44 | 416 | 1.324 | 3.2 | 0.05% | `k_radix2k_init_batch` |
| 45 | 16 | 1.183 | 73.9 | 0.05% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=6, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 46 | 288 | 0.700 | 2.4 | 0.03% | `k_silu_inplace_f32` |
| 47 | 24 | 0.651 | 27.1 | 0.03% | `volta_s884gemm_fp16_128x128_ldg8_nn` |
| 48 | 48 | 0.527 | 11.0 | 0.02% | `k_gdn_exp_gate_beta_batch_f32` |
| 49 | 415 | 0.510 | 1.2 | 0.02% | `[CUDA memset]` |
| 50 | 16 | 0.443 | 27.7 | 0.02% | `k_split_kv_raw_batch_f32` |
| 51 | 1 | 0.391 | 391.0 | 0.02% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 52 | 2 | 0.210 | 105.1 | 0.01% | `k_embed_batch_q4k_f32` |
| 53 | 48 | 0.120 | 2.5 | 0.00% | `k_ssm_conv1d_update_state_f32` |
| 54 | 16 | 0.082 | 5.1 | 0.00% | `k_scale_inplace_f32` |
| 55 | 1 | 0.005 | 5.3 | 0.00% | `k_rmsnorm_gate_up_f32` |
| 56 | 1 | 0.004 | 3.9 | 0.00% | `k_argmax_pass1_f32` |
| 57 | 1 | 0.004 | 3.5 | 0.00% | `k_softcap_f32` |
| 58 | 1 | 0.003 | 3.0 | 0.00% | `k_gated_norm_down_apply_vec4_f32` |
| 59 | 1 | 0.002 | 2.5 | 0.00% | `k_argmax_pass2_f32` |
| 60 | 1 | 0.002 | 2.4 | 0.00% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 61 | 1 | 0.002 | 2.0 | 0.00% | `[CUDA memcpy DtoH]` |

## 2. Decode (64 tok, `B=1`, `ctx=10240..10303`) — 40 unique kernels, 66,624 launches (1041.0/tok), 516.87 ms (8.076 ms/tok)

| # | Calls (64t) | Calls/tok | Total (ms) | ms/tok | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 7,040 | 110.0 | 75.536 | 1.1802 | 10.7 | 14.61% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=0>` |
| 2 | 1,984 | 31.0 | 62.417 | 0.9753 | 31.5 | 12.08% | `k_moe_q4k_gate_up_swiglu_9exp_f32` |
| 3 | 512 | 8.0 | 57.229 | 0.8942 | 111.8 | 11.07% | `k_mla_sparse_attn_splitk_4h_q8` |
| 4 | 896 | 14.0 | 48.107 | 0.7517 | 53.7 | 9.31% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 5 | 960 | 15.0 | 39.001 | 0.6094 | 40.6 | 7.55% | `k_moe_down_combine_9exp_f32<int=14, int=14>` |
| 6 | 9,280 | 145.0 | 37.979 | 0.5934 | 4.1 | 7.35% | `k_rmsnorm_gate_up_f32` |
| 7 | 1,024 | 16.0 | 25.077 | 0.3918 | 24.5 | 4.85% | `k_moe_down_combine_9exp_f32<int=12, int=12>` |
| 8 | 9,280 | 145.0 | 24.303 | 0.3797 | 2.6 | 4.70% | `k_gated_norm_down_apply_vec4_f32` |
| 9 | 2,048 | 32.0 | 19.148 | 0.2992 | 9.3 | 3.70% | `k_radix_pick_bin` |
| 10 | 1,984 | 31.0 | 17.571 | 0.2745 | 8.9 | 3.40% | `k_moe_sigmoid_topk_warp_f32` |
| 11 | 1,024 | 16.0 | 14.506 | 0.2267 | 14.2 | 2.81% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=1>` |
| 12 | 7,296 | 114.0 | 12.666 | 0.1979 | 1.7 | 2.45% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 13 | 1,984 | 31.0 | 9.934 | 0.1552 | 5.0 | 1.92% | `k_moe_router_gemv_192b_f32` |
| 14 | 1,536 | 24.0 | 9.285 | 0.1451 | 6.0 | 1.80% | `k_gdn_step_1tok_direct_f32` |
| 15 | 1,536 | 24.0 | 9.042 | 0.1413 | 5.9 | 1.75% | `k_gdn_alpha_beta_q4k_fused_f32` |
| 16 | 2,048 | 32.0 | 5.950 | 0.0930 | 2.9 | 1.15% | `k_rope_yarn_f32` |
| 17 | 512 | 8.0 | 5.290 | 0.0827 | 10.3 | 1.02% | `k_mla_kb_absorb_concat_q5_0_f32` |
| 18 | 512 | 8.0 | 5.157 | 0.0806 | 10.1 | 1.00% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 19 | 1,984 | 31.0 | 4.951 | 0.0774 | 2.5 | 0.96% | `k_quantize_q8_1_batch_f32` |
| 20 | 512 | 8.0 | 4.409 | 0.0689 | 8.6 | 0.85% | `k_mla_vb_gate_q4_k_f32` |
| 21 | 1,536 | 24.0 | 3.740 | 0.0584 | 2.4 | 0.72% | `k_ssm_conv1d_silu_f32` |
| 22 | 1,536 | 24.0 | 3.399 | 0.0531 | 2.2 | 0.66% | `k_gdn_rmsnorm_gate_f32` |
| 23 | 2,048 | 32.0 | 3.386 | 0.0529 | 1.7 | 0.66% | `k_radix_hist` |
| 24 | 512 | 8.0 | 3.308 | 0.0517 | 6.5 | 0.64% | `k_indexer_relu_wsum_f32` |
| 25 | 1,536 | 24.0 | 2.934 | 0.0458 | 1.9 | 0.57% | `k_gdn_qk_l2norm_batch_f32` |
| 26 | 512 | 8.0 | 2.843 | 0.0444 | 5.6 | 0.55% | `k_mla_sparse_attn_merge_f32` |
| 27 | 1,024 | 16.0 | 1.591 | 0.0249 | 1.6 | 0.31% | `k_f32_to_f16` |
| 28 | 512 | 8.0 | 1.355 | 0.0212 | 2.6 | 0.26% | `k_rmsnorm_f32` |
| 29 | 512 | 8.0 | 1.093 | 0.0171 | 2.1 | 0.21% | `k_store_kv_q8` |
| 30 | 512 | 8.0 | 1.014 | 0.0158 | 2.0 | 0.20% | `k_radix_emit_gt` |
| 31 | 512 | 8.0 | 0.963 | 0.0151 | 1.9 | 0.19% | `k_scale_inplace_f32` |
| 32 | 512 | 8.0 | 0.873 | 0.0136 | 1.7 | 0.17% | `k_radix_emit_eq` |
| 33 | 512 | 8.0 | 0.784 | 0.0123 | 1.5 | 0.15% | `k_split_q_mla_f32` |
| 34 | 512 | 8.0 | 0.777 | 0.0121 | 1.5 | 0.15% | `k_radix_init` |
| 35 | 64 | 1.0 | 0.415 | 0.0065 | 6.5 | 0.08% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, float, bool=0>` |
| 36 | 64 | 1.0 | 0.238 | 0.0037 | 3.7 | 0.05% | `k_argmax_pass1_f32` |
| 37 | 64 | 1.0 | 0.198 | 0.0031 | 3.1 | 0.04% | `k_softcap_f32` |
| 38 | 64 | 1.0 | 0.161 | 0.0025 | 2.5 | 0.03% | `k_argmax_pass2_f32` |
| 39 | 64 | 1.0 | 0.148 | 0.0023 | 2.3 | 0.03% | `k_swiglu_clamp_f32` |
| 40 | 64 | 1.0 | 0.087 | 0.0014 | 1.4 | 0.02% | `[CUDA memcpy DtoH]` |

# GigaChat4 Kernel Telemetry (72cdcaac2)

- **Query**: `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp` (MTP=OFF, temp=0)
- **Production CUDA-Graph**: `prefill: 10240 tok in 2386.6 ms (4290.63 tok/s) | decode: 64 tok in 493.4 ms (129.71 tok/s)`

## Prefill (10,240 tok) — 62 unique kernels, 10,825 launches, 2356.93 ms GPU

| # | Calls | Total (ms) | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|:---|
| 1 | 416 | 443.801 | 1066.8 | 18.83% | `k_flash_mla_sparse_wmma_q8` |
| 2 | 62 | 400.825 | 6464.9 | 17.01% | `k_moe_prefill_gu_swiglu_hmma_q4k` |
| 3 | 214 | 309.460 | 1446.1 | 13.13% | `cutlass::Kernel2<cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8>` |
| 4 | 30 | 164.912 | 5497.1 | 7.00% | `k_moe_prefill_down_hmma<int=14>` |
| 5 | 32 | 130.380 | 4074.4 | 5.53% | `k_moe_prefill_down_hmma<int=12>` |
| 6 | 416 | 130.017 | 312.5 | 5.52% | `k_flash_indexer_wmma_f16` |
| 7 | 48 | 90.580 | 1887.1 | 3.84% | `k_gdn_chunk64_wy_prep` |
| 8 | 520 | 88.733 | 170.6 | 3.76% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 9 | 48 | 69.050 | 1438.5 | 2.93% | `k_gdn_chunk64_state_recur` |
| 10 | 288 | 59.190 | 205.5 | 2.51% | `k_gated_norm_apply_batch_f32` |
| 11 | 204 | 51.221 | 251.1 | 2.17% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 12 | 304 | 43.350 | 142.6 | 1.84% | `k_rmsnorm_batch_f32` |
| 13 | 1,022 | 36.141 | 35.4 | 1.53% | `k_f32_to_f16` |
| 14 | 382 | 31.872 | 83.4 | 1.35% | `volta_s884gemm_128x128_ldg8_f2f_tn` |
| 15 | 78 | 24.283 | 311.3 | 1.03% | `volta_s884gemm_fp16_256x128_ldg8_tn` |
| 16 | 1,248 | 21.875 | 17.5 | 0.93% | `k_radix2k_hist_batch` |
| 17 | 48 | 20.856 | 434.5 | 0.88% | `k_ssm_conv1d_silu_batch_par_f32` |
| 18 | 56 | 19.822 | 354.0 | 0.84% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=14, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 19 | 256 | 17.220 | 67.3 | 0.73% | `volta_sgemm_128x32_tn` |
| 20 | 32 | 14.763 | 461.3 | 0.63% | `volta_s884gemm_fp16_64x128_ldg8_tn` |
| 21 | 126 | 13.671 | 108.5 | 0.58% | `[CUDA memcpy DtoD]` |
| 22 | 32 | 13.351 | 417.2 | 0.57% | `k_transpose_th_to_ht_f32_to_f16` |
| 23 | 16 | 12.805 | 800.3 | 0.54% | `k_concat_qcur_ht_to_th_f32` |
| 24 | 64 | 12.802 | 200.0 | 0.54% | `k_rope_yarn_batch_f32` |
| 25 | 48 | 12.755 | 265.7 | 0.54% | `k_mul_sigmoid_scale_f32` |
| 26 | 48 | 12.457 | 259.5 | 0.53% | `k_rmsnorm_heads_f32` |
| 27 | 48 | 12.430 | 259.0 | 0.53% | `k_gdn_qk_l2norm_batch_f32` |
| 28 | 62 | 11.816 | 190.6 | 0.50% | `k_moe_group_tokens_gpu` |
| 29 | 176 | 9.918 | 56.4 | 0.42% | `volta_s884gemm_fp16_64x64_ldg8_nn` |
| 30 | 1,248 | 9.051 | 7.3 | 0.38% | `k_radix2k_pick_batch` |
| 31 | 256 | 8.080 | 31.6 | 0.34% | `k_dequant_kv_q8_to_f16` |
| 32 | 62 | 7.738 | 124.8 | 0.33% | `k_moe_sigmoid_topk_batch_f32` |
| 33 | 112 | 6.945 | 62.0 | 0.29% | `volta_s884gemm_fp16_128x128_ldg8_tn` |
| 34 | 128 | 5.603 | 43.8 | 0.24% | `cutlass::Kernel2<cutlass_70_wmma_tensorop_s161616gemm_f16_32x32_64x2_tn_align8>` |
| 35 | 256 | 4.907 | 19.2 | 0.21% | `k_mla_softmax_to_f16_fast` |
| 36 | 16 | 4.481 | 280.1 | 0.19% | `k_split_q_mla_batch_f32` |
| 37 | 64 | 4.159 | 65.0 | 0.18% | `k_swiglu_clamp_f32` |
| 38 | 16 | 4.152 | 259.5 | 0.18% | `k_vb_gate_ht_to_th_f32` |
| 39 | 80 | 3.451 | 43.1 | 0.15% | `volta_s884gemm_fp16_128x256_ldg8_tn` |
| 40 | 416 | 3.188 | 7.7 | 0.14% | `k_radix2k_emit_gt_batch` |
| 41 | 416 | 2.800 | 6.7 | 0.12% | `k_radix2k_emit_eq_batch` |
| 42 | 16 | 2.353 | 147.1 | 0.10% | `k_store_kv_batch_q8` |
| 43 | 56 | 1.983 | 35.4 | 0.08% | `volta_s884gemm_fp16_128x64_ldg8_nn` |
| 44 | 62 | 1.501 | 24.2 | 0.06% | `k_moe_build_tiles_bm64` |
| 45 | 416 | 1.326 | 3.2 | 0.06% | `k_radix2k_init_batch` |
| 46 | 16 | 1.180 | 73.7 | 0.05% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=6, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 47 | 288 | 0.707 | 2.5 | 0.03% | `k_silu_inplace_f32` |
| 48 | 24 | 0.654 | 27.3 | 0.03% | `volta_s884gemm_fp16_128x128_ldg8_nn` |
| 49 | 48 | 0.528 | 11.0 | 0.02% | `k_gdn_exp_gate_beta_batch_f32` |
| 50 | 415 | 0.516 | 1.2 | 0.02% | `[CUDA memset]` |
| 51 | 16 | 0.440 | 27.5 | 0.02% | `k_split_kv_raw_batch_f32` |
| 52 | 1 | 0.390 | 390.1 | 0.02% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 53 | 2 | 0.210 | 105.2 | 0.01% | `k_embed_batch_q4k_f32` |
| 54 | 48 | 0.120 | 2.5 | 0.01% | `k_ssm_conv1d_update_state_f32` |
| 55 | 16 | 0.084 | 5.2 | 0.00% | `k_scale_inplace_f32` |
| 56 | 1 | 0.005 | 5.1 | 0.00% | `k_rmsnorm_gate_up_f32` |
| 57 | 1 | 0.004 | 3.9 | 0.00% | `k_argmax_pass1_f32` |
| 58 | 1 | 0.003 | 3.4 | 0.00% | `k_gated_norm_down_apply_vec4_f32` |
| 59 | 1 | 0.003 | 3.3 | 0.00% | `k_softcap_f32` |
| 60 | 1 | 0.003 | 2.5 | 0.00% | `k_argmax_pass2_f32` |
| 61 | 1 | 0.002 | 2.3 | 0.00% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 62 | 1 | 0.002 | 2.3 | 0.00% | `[CUDA memcpy DtoH]` |

## Decode (64 tok, B=1) — 40 unique kernels, 62,976 launches (984.0/tok), 457.54 ms (7.149 ms/tok)

| # | Calls | Calls/tok | Total (ms) | ms/tok | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 7,040 | 110.0 | 75.424 | 1.1785 | 10.7 | 16.48% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=0>` |
| 2 | 1,984 | 31.0 | 54.421 | 0.8503 | 27.4 | 11.89% | `k_moe_q4k_gate_up_swiglu_9exp_f32` |
| 3 | 896 | 14.0 | 48.191 | 0.7530 | 53.8 | 10.53% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 4 | 9,280 | 145.0 | 37.803 | 0.5907 | 4.1 | 8.26% | `k_rmsnorm_gate_up_f32` |
| 5 | 512 | 8.0 | 37.076 | 0.5793 | 72.4 | 8.10% | `k_mla_sparse_attn_splitk_4h_q8` |
| 6 | 960 | 15.0 | 27.631 | 0.4317 | 28.8 | 6.04% | `k_moe_down_combine_9exp_f32<int=14, int=14>` |
| 7 | 9,280 | 145.0 | 26.797 | 0.4187 | 2.9 | 5.86% | `k_gated_norm_down_apply_vec4_f32` |
| 8 | 1,024 | 16.0 | 22.023 | 0.3441 | 21.5 | 4.81% | `k_moe_down_combine_9exp_q4k_u4_f32` |
| 9 | 1,984 | 31.0 | 17.676 | 0.2762 | 8.9 | 3.86% | `k_moe_sigmoid_topk_warp_f32` |
| 10 | 1,024 | 16.0 | 14.599 | 0.2281 | 14.3 | 3.19% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=1>` |
| 11 | 1,984 | 31.0 | 9.918 | 0.1550 | 5.0 | 2.17% | `k_moe_router_gemv_192b_f32` |
| 12 | 1,536 | 24.0 | 9.565 | 0.1495 | 6.2 | 2.09% | `k_gdn_step_1tok_direct_f32` |
| 13 | 1,536 | 24.0 | 9.092 | 0.1421 | 5.9 | 1.99% | `k_gdn_alpha_beta_q4k_fused_f32` |
| 14 | 2,048 | 32.0 | 6.428 | 0.1004 | 3.1 | 1.40% | `k_rope_yarn_f32` |
| 15 | 3,648 | 57.0 | 6.424 | 0.1004 | 1.8 | 1.40% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 16 | 512 | 8.0 | 5.865 | 0.0916 | 11.5 | 1.28% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 17 | 512 | 8.0 | 5.291 | 0.0827 | 10.3 | 1.16% | `k_mla_kb_absorb_concat_q5_0_f32` |
| 18 | 1,984 | 31.0 | 5.024 | 0.0785 | 2.5 | 1.10% | `k_quantize_q8_1_batch_f32` |
| 19 | 512 | 8.0 | 4.434 | 0.0693 | 8.7 | 0.97% | `k_mla_vb_gate_q4_k_f32` |
| 20 | 2,048 | 32.0 | 3.647 | 0.0570 | 1.8 | 0.80% | `k_radix_pick_bin` |
| 21 | 1,536 | 24.0 | 3.627 | 0.0567 | 2.4 | 0.79% | `k_ssm_conv1d_silu_f32` |
| 22 | 512 | 8.0 | 3.530 | 0.0552 | 6.9 | 0.77% | `k_indexer_relu_wsum_f32` |
| 23 | 2,048 | 32.0 | 3.530 | 0.0552 | 1.7 | 0.77% | `k_radix_hist` |
| 24 | 1,536 | 24.0 | 3.509 | 0.0548 | 2.3 | 0.77% | `k_gdn_rmsnorm_gate_f32` |
| 25 | 1,536 | 24.0 | 3.107 | 0.0485 | 2.0 | 0.68% | `k_gdn_qk_l2norm_batch_f32` |
| 26 | 512 | 8.0 | 2.917 | 0.0456 | 5.7 | 0.64% | `k_mla_sparse_attn_merge_f32` |
| 27 | 1,024 | 16.0 | 1.610 | 0.0252 | 1.6 | 0.35% | `k_f32_to_f16` |
| 28 | 512 | 8.0 | 1.341 | 0.0209 | 2.6 | 0.29% | `k_rmsnorm_f32` |
| 29 | 512 | 8.0 | 1.127 | 0.0176 | 2.2 | 0.25% | `k_store_kv_q8` |
| 30 | 512 | 8.0 | 1.028 | 0.0161 | 2.0 | 0.22% | `k_radix_emit_gt` |
| 31 | 512 | 8.0 | 1.008 | 0.0158 | 2.0 | 0.22% | `k_radix_emit_eq` |
| 32 | 512 | 8.0 | 0.932 | 0.0146 | 1.8 | 0.20% | `k_scale_inplace_f32` |
| 33 | 512 | 8.0 | 0.894 | 0.0140 | 1.7 | 0.20% | `k_split_q_mla_f32` |
| 34 | 512 | 8.0 | 0.776 | 0.0121 | 1.5 | 0.17% | `k_radix_init` |
| 35 | 64 | 1.0 | 0.421 | 0.0066 | 6.6 | 0.09% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, float, bool=0>` |
| 36 | 64 | 1.0 | 0.240 | 0.0038 | 3.8 | 0.05% | `k_argmax_pass1_f32` |
| 37 | 64 | 1.0 | 0.215 | 0.0034 | 3.4 | 0.05% | `k_softcap_f32` |
| 38 | 64 | 1.0 | 0.161 | 0.0025 | 2.5 | 0.04% | `k_argmax_pass2_f32` |
| 39 | 64 | 1.0 | 0.148 | 0.0023 | 2.3 | 0.03% | `k_swiglu_clamp_f32` |
| 40 | 64 | 1.0 | 0.090 | 0.0014 | 1.4 | 0.02% | `[CUDA memcpy DtoH]` |

# GigaChat4 Kernel Telemetry (bd32478d8)

- **Query**: `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp` (MTP=OFF, temp=0)
- **Production CUDA-Graph**: `prefill: 10240 tok in 2527.7 ms (4051.07 tok/s) | decode: 64 tok in 518.5 ms (123.44 tok/s)`

## Prefill (10,240 tok) — 61 unique kernels, 10,777 launches, 2499.99 ms GPU

| # | Calls | Total (ms) | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|:---|
| 1 | 416 | 470.892 | 1132.0 | 18.84% | `k_flash_mla_sparse_wmma_q8` |
| 2 | 62 | 400.644 | 6462.0 | 16.03% | `k_moe_prefill_gu_swiglu_hmma_q4k` |
| 3 | 214 | 309.889 | 1448.1 | 12.40% | `cutlass::Kernel2<cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8>` |
| 4 | 48 | 244.666 | 5097.2 | 9.79% | `k_gdn_step_multi_4col_f32` |
| 5 | 30 | 195.067 | 6502.2 | 7.80% | `k_moe_prefill_down_hmma<int=14>` |
| 6 | 32 | 130.498 | 4078.1 | 5.22% | `k_moe_prefill_down_hmma<int=12>` |
| 7 | 416 | 129.882 | 312.2 | 5.20% | `k_flash_indexer_wmma_f16` |
| 8 | 520 | 88.917 | 171.0 | 3.56% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 9 | 288 | 59.176 | 205.5 | 2.37% | `k_gated_norm_apply_batch_f32` |
| 10 | 204 | 51.473 | 252.3 | 2.06% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 11 | 304 | 43.502 | 143.1 | 1.74% | `k_rmsnorm_batch_f32` |
| 12 | 1,022 | 36.167 | 35.4 | 1.45% | `k_f32_to_f16` |
| 13 | 382 | 31.684 | 82.9 | 1.27% | `volta_s884gemm_128x128_ldg8_f2f_tn` |
| 14 | 78 | 24.272 | 311.2 | 0.97% | `volta_s884gemm_fp16_256x128_ldg8_tn` |
| 15 | 1,248 | 21.885 | 17.5 | 0.88% | `k_radix2k_hist_batch` |
| 16 | 48 | 20.881 | 435.0 | 0.84% | `k_ssm_conv1d_silu_batch_par_f32` |
| 17 | 56 | 19.816 | 353.8 | 0.79% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=14, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 18 | 256 | 17.107 | 66.8 | 0.68% | `volta_sgemm_128x32_tn` |
| 19 | 32 | 14.994 | 468.6 | 0.60% | `volta_s884gemm_fp16_64x128_ldg8_tn` |
| 20 | 126 | 13.672 | 108.5 | 0.55% | `[CUDA memcpy DtoD]` |
| 21 | 32 | 13.358 | 417.4 | 0.53% | `k_transpose_th_to_ht_f32_to_f16` |
| 22 | 16 | 12.806 | 800.3 | 0.51% | `k_concat_qcur_ht_to_th_f32` |
| 23 | 64 | 12.789 | 199.8 | 0.51% | `k_rope_yarn_batch_f32` |
| 24 | 48 | 12.751 | 265.6 | 0.51% | `k_mul_sigmoid_scale_f32` |
| 25 | 48 | 12.465 | 259.7 | 0.50% | `k_rmsnorm_heads_f32` |
| 26 | 48 | 12.434 | 259.0 | 0.50% | `k_gdn_qk_l2norm_batch_f32` |
| 27 | 62 | 11.822 | 190.7 | 0.47% | `k_moe_group_tokens_gpu` |
| 28 | 176 | 9.924 | 56.4 | 0.40% | `volta_s884gemm_fp16_64x64_ldg8_nn` |
| 29 | 1,248 | 9.033 | 7.2 | 0.36% | `k_radix2k_pick_batch` |
| 30 | 256 | 8.081 | 31.6 | 0.32% | `k_dequant_kv_q8_to_f16` |
| 31 | 62 | 7.742 | 124.9 | 0.31% | `k_moe_sigmoid_topk_batch_f32` |
| 32 | 112 | 6.897 | 61.6 | 0.28% | `volta_s884gemm_fp16_128x128_ldg8_tn` |
| 33 | 128 | 5.651 | 44.1 | 0.23% | `cutlass::Kernel2<cutlass_70_wmma_tensorop_s161616gemm_f16_32x32_64x2_tn_align8>` |
| 34 | 256 | 4.911 | 19.2 | 0.20% | `k_mla_softmax_to_f16_fast` |
| 35 | 16 | 4.481 | 280.1 | 0.18% | `k_split_q_mla_batch_f32` |
| 36 | 64 | 4.155 | 64.9 | 0.17% | `k_swiglu_clamp_f32` |
| 37 | 16 | 4.154 | 259.6 | 0.17% | `k_vb_gate_ht_to_th_f32` |
| 38 | 80 | 3.456 | 43.2 | 0.14% | `volta_s884gemm_fp16_128x256_ldg8_tn` |
| 39 | 416 | 3.188 | 7.7 | 0.13% | `k_radix2k_emit_gt_batch` |
| 40 | 416 | 2.817 | 6.8 | 0.11% | `k_radix2k_emit_eq_batch` |
| 41 | 16 | 2.353 | 147.1 | 0.09% | `k_store_kv_batch_q8` |
| 42 | 56 | 1.986 | 35.5 | 0.08% | `volta_s884gemm_fp16_128x64_ldg8_nn` |
| 43 | 62 | 1.502 | 24.2 | 0.06% | `k_moe_build_tiles_bm64` |
| 44 | 416 | 1.317 | 3.2 | 0.05% | `k_radix2k_init_batch` |
| 45 | 16 | 1.180 | 73.8 | 0.05% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=6, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 46 | 288 | 0.701 | 2.4 | 0.03% | `k_silu_inplace_f32` |
| 47 | 24 | 0.653 | 27.2 | 0.03% | `volta_s884gemm_fp16_128x128_ldg8_nn` |
| 48 | 48 | 0.526 | 11.0 | 0.02% | `k_gdn_exp_gate_beta_batch_f32` |
| 49 | 415 | 0.512 | 1.2 | 0.02% | `[CUDA memset]` |
| 50 | 16 | 0.441 | 27.6 | 0.02% | `k_split_kv_raw_batch_f32` |
| 51 | 1 | 0.390 | 390.2 | 0.02% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 52 | 2 | 0.210 | 105.1 | 0.01% | `k_embed_batch_q4k_f32` |
| 53 | 48 | 0.121 | 2.5 | 0.00% | `k_ssm_conv1d_update_state_f32` |
| 54 | 16 | 0.082 | 5.1 | 0.00% | `k_scale_inplace_f32` |
| 55 | 1 | 0.005 | 5.1 | 0.00% | `k_rmsnorm_gate_up_f32` |
| 56 | 1 | 0.004 | 3.9 | 0.00% | `k_argmax_pass1_f32` |
| 57 | 1 | 0.003 | 3.3 | 0.00% | `k_softcap_f32` |
| 58 | 1 | 0.003 | 3.1 | 0.00% | `k_gated_norm_down_apply_vec4_f32` |
| 59 | 1 | 0.002 | 2.5 | 0.00% | `k_argmax_pass2_f32` |
| 60 | 1 | 0.002 | 2.3 | 0.00% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 61 | 1 | 0.002 | 2.2 | 0.00% | `[CUDA memcpy DtoH]` |

## Decode (64 tok, B=1) — 40 unique kernels, 66,624 launches (1041.0/tok), 481.03 ms (7.516 ms/tok)

| # | Calls | Calls/tok | Total (ms) | ms/tok | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 7,040 | 110.0 | 75.464 | 1.1791 | 10.7 | 15.69% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=0>` |
| 2 | 1,984 | 31.0 | 62.321 | 0.9738 | 31.4 | 12.96% | `k_moe_q4k_gate_up_swiglu_9exp_f32` |
| 3 | 896 | 14.0 | 47.751 | 0.7461 | 53.3 | 9.93% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 4 | 960 | 15.0 | 39.318 | 0.6143 | 41.0 | 8.17% | `k_moe_down_combine_9exp_f32<int=14, int=14>` |
| 5 | 9,280 | 145.0 | 37.957 | 0.5931 | 4.1 | 7.89% | `k_rmsnorm_gate_up_f32` |
| 6 | 512 | 8.0 | 36.535 | 0.5709 | 71.4 | 7.60% | `k_mla_sparse_attn_splitk_4h_q8` |
| 7 | 1,024 | 16.0 | 25.369 | 0.3964 | 24.8 | 5.27% | `k_moe_down_combine_9exp_f32<int=12, int=12>` |
| 8 | 9,280 | 145.0 | 24.471 | 0.3824 | 2.6 | 5.09% | `k_gated_norm_down_apply_vec4_f32` |
| 9 | 1,984 | 31.0 | 17.269 | 0.2698 | 8.7 | 3.59% | `k_moe_sigmoid_topk_warp_f32` |
| 10 | 1,024 | 16.0 | 14.692 | 0.2296 | 14.3 | 3.05% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=1>` |
| 11 | 7,296 | 114.0 | 12.489 | 0.1951 | 1.7 | 2.60% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 12 | 1,984 | 31.0 | 9.903 | 0.1547 | 5.0 | 2.06% | `k_moe_router_gemv_192b_f32` |
| 13 | 1,536 | 24.0 | 9.105 | 0.1423 | 5.9 | 1.89% | `k_gdn_step_1tok_direct_f32` |
| 14 | 1,536 | 24.0 | 9.081 | 0.1419 | 5.9 | 1.89% | `k_gdn_alpha_beta_q4k_fused_f32` |
| 15 | 2,048 | 32.0 | 6.041 | 0.0944 | 2.9 | 1.26% | `k_rope_yarn_f32` |
| 16 | 512 | 8.0 | 5.154 | 0.0805 | 10.1 | 1.07% | `k_mla_kb_absorb_concat_q5_0_f32` |
| 17 | 512 | 8.0 | 5.126 | 0.0801 | 10.0 | 1.07% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 18 | 1,984 | 31.0 | 5.013 | 0.0783 | 2.5 | 1.04% | `k_quantize_q8_1_batch_f32` |
| 19 | 512 | 8.0 | 4.535 | 0.0709 | 8.9 | 0.94% | `k_mla_vb_gate_q4_k_f32` |
| 20 | 1,536 | 24.0 | 3.766 | 0.0588 | 2.5 | 0.78% | `k_ssm_conv1d_silu_f32` |
| 21 | 2,048 | 32.0 | 3.721 | 0.0581 | 1.8 | 0.77% | `k_radix_pick_bin` |
| 22 | 2,048 | 32.0 | 3.562 | 0.0557 | 1.7 | 0.74% | `k_radix_hist` |
| 23 | 1,536 | 24.0 | 3.366 | 0.0526 | 2.2 | 0.70% | `k_gdn_rmsnorm_gate_f32` |
| 24 | 512 | 8.0 | 3.277 | 0.0512 | 6.4 | 0.68% | `k_indexer_relu_wsum_f32` |
| 25 | 512 | 8.0 | 2.940 | 0.0459 | 5.7 | 0.61% | `k_mla_sparse_attn_merge_f32` |
| 26 | 1,536 | 24.0 | 2.930 | 0.0458 | 1.9 | 0.61% | `k_gdn_qk_l2norm_batch_f32` |
| 27 | 1,024 | 16.0 | 1.630 | 0.0255 | 1.6 | 0.34% | `k_f32_to_f16` |
| 28 | 512 | 8.0 | 1.344 | 0.0210 | 2.6 | 0.28% | `k_rmsnorm_f32` |
| 29 | 512 | 8.0 | 1.131 | 0.0177 | 2.2 | 0.24% | `k_store_kv_q8` |
| 30 | 512 | 8.0 | 1.017 | 0.0159 | 2.0 | 0.21% | `k_radix_emit_eq` |
| 31 | 512 | 8.0 | 0.919 | 0.0144 | 1.8 | 0.19% | `k_scale_inplace_f32` |
| 32 | 512 | 8.0 | 0.913 | 0.0143 | 1.8 | 0.19% | `k_split_q_mla_f32` |
| 33 | 512 | 8.0 | 0.899 | 0.0140 | 1.8 | 0.19% | `k_radix_emit_gt` |
| 34 | 512 | 8.0 | 0.710 | 0.0111 | 1.4 | 0.15% | `k_radix_init` |
| 35 | 64 | 1.0 | 0.418 | 0.0065 | 6.5 | 0.09% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, float, bool=0>` |
| 36 | 64 | 1.0 | 0.252 | 0.0039 | 3.9 | 0.05% | `k_argmax_pass1_f32` |
| 37 | 64 | 1.0 | 0.214 | 0.0034 | 3.4 | 0.04% | `k_softcap_f32` |
| 38 | 64 | 1.0 | 0.170 | 0.0027 | 2.7 | 0.04% | `k_swiglu_clamp_f32` |
| 39 | 64 | 1.0 | 0.160 | 0.0025 | 2.5 | 0.03% | `k_argmax_pass2_f32` |
| 40 | 64 | 1.0 | 0.100 | 0.0016 | 1.6 | 0.02% | `[CUDA memcpy DtoH]` |

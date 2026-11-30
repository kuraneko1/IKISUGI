# GigaChat4 Kernel Telemetry (7895ffbb3)

- **Query**: `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp` (MTP=OFF, temp=0)
- **Production CUDA-Graph**: `prefill: 10240 tok in 2469.1 ms (4147.20 tok/s) | decode: 64 tok in 503.4 ms (127.15 tok/s)`

## Prefill (10,240 tok) — 61 unique kernels, 10,777 launches, 2440.14 ms GPU

| # | Calls | Total (ms) | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|:---|
| 1 | 416 | 443.878 | 1067.0 | 18.19% | `k_flash_mla_sparse_wmma_q8` |
| 2 | 62 | 400.900 | 6466.1 | 16.43% | `k_moe_prefill_gu_swiglu_hmma_q4k` |
| 3 | 214 | 309.883 | 1448.1 | 12.70% | `cutlass::Kernel2<cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8>` |
| 4 | 48 | 242.074 | 5043.2 | 9.92% | `k_gdn_step_multi_4col_f32` |
| 5 | 30 | 165.052 | 5501.7 | 6.76% | `k_moe_prefill_down_hmma<int=14>` |
| 6 | 32 | 130.364 | 4073.9 | 5.34% | `k_moe_prefill_down_hmma<int=12>` |
| 7 | 416 | 129.939 | 312.4 | 5.33% | `k_flash_indexer_wmma_f16` |
| 8 | 520 | 88.776 | 170.7 | 3.64% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 9 | 288 | 59.168 | 205.4 | 2.42% | `k_gated_norm_apply_batch_f32` |
| 10 | 204 | 51.464 | 252.3 | 2.11% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 11 | 304 | 43.367 | 142.7 | 1.78% | `k_rmsnorm_batch_f32` |
| 12 | 1,022 | 36.142 | 35.4 | 1.48% | `k_f32_to_f16` |
| 13 | 382 | 31.717 | 83.0 | 1.30% | `volta_s884gemm_128x128_ldg8_f2f_tn` |
| 14 | 78 | 24.300 | 311.5 | 1.00% | `volta_s884gemm_fp16_256x128_ldg8_tn` |
| 15 | 1,248 | 21.876 | 17.5 | 0.90% | `k_radix2k_hist_batch` |
| 16 | 48 | 20.877 | 434.9 | 0.86% | `k_ssm_conv1d_silu_batch_par_f32` |
| 17 | 56 | 19.803 | 353.6 | 0.81% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=14, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 18 | 256 | 17.148 | 67.0 | 0.70% | `volta_sgemm_128x32_tn` |
| 19 | 32 | 14.781 | 461.9 | 0.61% | `volta_s884gemm_fp16_64x128_ldg8_tn` |
| 20 | 126 | 13.656 | 108.4 | 0.56% | `[CUDA memcpy DtoD]` |
| 21 | 32 | 13.357 | 417.4 | 0.55% | `k_transpose_th_to_ht_f32_to_f16` |
| 22 | 16 | 12.824 | 801.5 | 0.53% | `k_concat_qcur_ht_to_th_f32` |
| 23 | 64 | 12.779 | 199.7 | 0.52% | `k_rope_yarn_batch_f32` |
| 24 | 48 | 12.755 | 265.7 | 0.52% | `k_mul_sigmoid_scale_f32` |
| 25 | 48 | 12.470 | 259.8 | 0.51% | `k_rmsnorm_heads_f32` |
| 26 | 48 | 12.434 | 259.0 | 0.51% | `k_gdn_qk_l2norm_batch_f32` |
| 27 | 62 | 11.796 | 190.3 | 0.48% | `k_moe_group_tokens_gpu` |
| 28 | 176 | 9.921 | 56.4 | 0.41% | `volta_s884gemm_fp16_64x64_ldg8_nn` |
| 29 | 1,248 | 9.066 | 7.3 | 0.37% | `k_radix2k_pick_batch` |
| 30 | 256 | 8.081 | 31.6 | 0.33% | `k_dequant_kv_q8_to_f16` |
| 31 | 62 | 7.741 | 124.9 | 0.32% | `k_moe_sigmoid_topk_batch_f32` |
| 32 | 112 | 6.931 | 61.9 | 0.28% | `volta_s884gemm_fp16_128x128_ldg8_tn` |
| 33 | 128 | 5.656 | 44.2 | 0.23% | `cutlass::Kernel2<cutlass_70_wmma_tensorop_s161616gemm_f16_32x32_64x2_tn_align8>` |
| 34 | 256 | 4.911 | 19.2 | 0.20% | `k_mla_softmax_to_f16_fast` |
| 35 | 16 | 4.483 | 280.2 | 0.18% | `k_split_q_mla_batch_f32` |
| 36 | 16 | 4.153 | 259.5 | 0.17% | `k_vb_gate_ht_to_th_f32` |
| 37 | 64 | 4.151 | 64.9 | 0.17% | `k_swiglu_clamp_f32` |
| 38 | 80 | 3.454 | 43.2 | 0.14% | `volta_s884gemm_fp16_128x256_ldg8_tn` |
| 39 | 416 | 3.198 | 7.7 | 0.13% | `k_radix2k_emit_gt_batch` |
| 40 | 416 | 2.803 | 6.7 | 0.11% | `k_radix2k_emit_eq_batch` |
| 41 | 16 | 2.352 | 147.0 | 0.10% | `k_store_kv_batch_q8` |
| 42 | 56 | 1.985 | 35.5 | 0.08% | `volta_s884gemm_fp16_128x64_ldg8_nn` |
| 43 | 62 | 1.502 | 24.2 | 0.06% | `k_moe_build_tiles_bm64` |
| 44 | 416 | 1.328 | 3.2 | 0.05% | `k_radix2k_init_batch` |
| 45 | 16 | 1.181 | 73.8 | 0.05% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=6, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 46 | 288 | 0.711 | 2.5 | 0.03% | `k_silu_inplace_f32` |
| 47 | 24 | 0.653 | 27.2 | 0.03% | `volta_s884gemm_fp16_128x128_ldg8_nn` |
| 48 | 48 | 0.528 | 11.0 | 0.02% | `k_gdn_exp_gate_beta_batch_f32` |
| 49 | 415 | 0.500 | 1.2 | 0.02% | `[CUDA memset]` |
| 50 | 16 | 0.440 | 27.5 | 0.02% | `k_split_kv_raw_batch_f32` |
| 51 | 1 | 0.390 | 389.7 | 0.02% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 52 | 2 | 0.210 | 105.0 | 0.01% | `k_embed_batch_q4k_f32` |
| 53 | 48 | 0.119 | 2.5 | 0.00% | `k_ssm_conv1d_update_state_f32` |
| 54 | 16 | 0.089 | 5.6 | 0.00% | `k_scale_inplace_f32` |
| 55 | 1 | 0.005 | 5.2 | 0.00% | `k_rmsnorm_gate_up_f32` |
| 56 | 1 | 0.004 | 4.0 | 0.00% | `k_argmax_pass1_f32` |
| 57 | 1 | 0.003 | 3.4 | 0.00% | `k_softcap_f32` |
| 58 | 1 | 0.003 | 3.1 | 0.00% | `k_gated_norm_down_apply_vec4_f32` |
| 59 | 1 | 0.002 | 2.5 | 0.00% | `k_argmax_pass2_f32` |
| 60 | 1 | 0.002 | 2.3 | 0.00% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 61 | 1 | 0.002 | 2.0 | 0.00% | `[CUDA memcpy DtoH]` |

## Decode (64 tok, B=1) — 40 unique kernels, 62,976 launches (984.0/tok), 467.38 ms (7.303 ms/tok)

| # | Calls | Calls/tok | Total (ms) | ms/tok | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 7,040 | 110.0 | 75.469 | 1.1792 | 10.7 | 16.15% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=0>` |
| 2 | 1,984 | 31.0 | 54.494 | 0.8515 | 27.5 | 11.66% | `k_moe_q4k_gate_up_swiglu_9exp_f32` |
| 3 | 896 | 14.0 | 48.176 | 0.7528 | 53.8 | 10.31% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 4 | 960 | 15.0 | 39.486 | 0.6170 | 41.1 | 8.45% | `k_moe_down_combine_9exp_f32<int=14, int=14>` |
| 5 | 9,280 | 145.0 | 37.892 | 0.5921 | 4.1 | 8.11% | `k_rmsnorm_gate_up_f32` |
| 6 | 512 | 8.0 | 36.983 | 0.5779 | 72.2 | 7.91% | `k_mla_sparse_attn_splitk_4h_q8` |
| 7 | 9,280 | 145.0 | 26.580 | 0.4153 | 2.9 | 5.69% | `k_gated_norm_down_apply_vec4_f32` |
| 8 | 1,024 | 16.0 | 21.853 | 0.3414 | 21.3 | 4.68% | `k_moe_down_combine_9exp_q4k_u4_f32` |
| 9 | 1,984 | 31.0 | 17.580 | 0.2747 | 8.9 | 3.76% | `k_moe_sigmoid_topk_warp_f32` |
| 10 | 1,024 | 16.0 | 14.494 | 0.2265 | 14.2 | 3.10% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=1>` |
| 11 | 1,984 | 31.0 | 9.897 | 0.1546 | 5.0 | 2.12% | `k_moe_router_gemv_192b_f32` |
| 12 | 1,536 | 24.0 | 9.349 | 0.1461 | 6.1 | 2.00% | `k_gdn_step_1tok_direct_f32` |
| 13 | 1,536 | 24.0 | 9.138 | 0.1428 | 5.9 | 1.96% | `k_gdn_alpha_beta_q4k_fused_f32` |
| 14 | 3,648 | 57.0 | 6.408 | 0.1001 | 1.8 | 1.37% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 15 | 2,048 | 32.0 | 6.273 | 0.0980 | 3.1 | 1.34% | `k_rope_yarn_f32` |
| 16 | 512 | 8.0 | 5.223 | 0.0816 | 10.2 | 1.12% | `k_mla_kb_absorb_concat_q5_0_f32` |
| 17 | 512 | 8.0 | 5.214 | 0.0815 | 10.2 | 1.12% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 18 | 1,984 | 31.0 | 4.970 | 0.0776 | 2.5 | 1.06% | `k_quantize_q8_1_batch_f32` |
| 19 | 512 | 8.0 | 4.332 | 0.0677 | 8.5 | 0.93% | `k_mla_vb_gate_q4_k_f32` |
| 20 | 1,536 | 24.0 | 3.564 | 0.0557 | 2.3 | 0.76% | `k_ssm_conv1d_silu_f32` |
| 21 | 2,048 | 32.0 | 3.556 | 0.0556 | 1.7 | 0.76% | `k_radix_pick_bin` |
| 22 | 1,536 | 24.0 | 3.553 | 0.0555 | 2.3 | 0.76% | `k_gdn_rmsnorm_gate_f32` |
| 23 | 512 | 8.0 | 3.443 | 0.0538 | 6.7 | 0.74% | `k_indexer_relu_wsum_f32` |
| 24 | 2,048 | 32.0 | 3.434 | 0.0537 | 1.7 | 0.73% | `k_radix_hist` |
| 25 | 1,536 | 24.0 | 3.144 | 0.0491 | 2.0 | 0.67% | `k_gdn_qk_l2norm_batch_f32` |
| 26 | 512 | 8.0 | 2.943 | 0.0460 | 5.7 | 0.63% | `k_mla_sparse_attn_merge_f32` |
| 27 | 1,024 | 16.0 | 1.837 | 0.0287 | 1.8 | 0.39% | `k_f32_to_f16` |
| 28 | 512 | 8.0 | 1.357 | 0.0212 | 2.7 | 0.29% | `k_rmsnorm_f32` |
| 29 | 512 | 8.0 | 1.117 | 0.0175 | 2.2 | 0.24% | `k_store_kv_q8` |
| 30 | 512 | 8.0 | 1.039 | 0.0162 | 2.0 | 0.22% | `k_radix_emit_gt` |
| 31 | 512 | 8.0 | 1.005 | 0.0157 | 2.0 | 0.22% | `k_radix_emit_eq` |
| 32 | 512 | 8.0 | 0.904 | 0.0141 | 1.8 | 0.19% | `k_scale_inplace_f32` |
| 33 | 512 | 8.0 | 0.768 | 0.0120 | 1.5 | 0.16% | `k_split_q_mla_f32` |
| 34 | 512 | 8.0 | 0.641 | 0.0100 | 1.3 | 0.14% | `k_radix_init` |
| 35 | 64 | 1.0 | 0.419 | 0.0065 | 6.5 | 0.09% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, float, bool=0>` |
| 36 | 64 | 1.0 | 0.240 | 0.0037 | 3.7 | 0.05% | `k_argmax_pass1_f32` |
| 37 | 64 | 1.0 | 0.198 | 0.0031 | 3.1 | 0.04% | `k_softcap_f32` |
| 38 | 64 | 1.0 | 0.165 | 0.0026 | 2.6 | 0.04% | `k_swiglu_clamp_f32` |
| 39 | 64 | 1.0 | 0.158 | 0.0025 | 2.5 | 0.03% | `k_argmax_pass2_f32` |
| 40 | 64 | 1.0 | 0.090 | 0.0014 | 1.4 | 0.02% | `[CUDA memcpy DtoH]` |

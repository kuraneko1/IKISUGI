# GigaChat4 Kernel Telemetry (503fa5401)

- **Query**: `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp` (MTP=OFF, temp=0)
- **Production CUDA-Graph**: `prefill: 10240 tok in 2468.8 ms (4147.75 tok/s) | decode: 64 tok in 493.0 ms (129.80 tok/s)`

## Prefill (10,240 tok) — 61 unique kernels, 10,777 launches, 2439.08 ms GPU

| # | Calls | Total (ms) | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|:---|
| 1 | 416 | 443.785 | 1066.8 | 18.19% | `k_flash_mla_sparse_wmma_q8` |
| 2 | 62 | 400.582 | 6461.0 | 16.42% | `k_moe_prefill_gu_swiglu_hmma_q4k` |
| 3 | 214 | 309.693 | 1447.2 | 12.70% | `cutlass::Kernel2<cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8>` |
| 4 | 48 | 242.124 | 5044.3 | 9.93% | `k_gdn_step_multi_4col_f32` |
| 5 | 30 | 164.833 | 5494.4 | 6.76% | `k_moe_prefill_down_hmma<int=14>` |
| 6 | 32 | 130.232 | 4069.8 | 5.34% | `k_moe_prefill_down_hmma<int=12>` |
| 7 | 416 | 129.904 | 312.3 | 5.33% | `k_flash_indexer_wmma_f16` |
| 8 | 520 | 88.817 | 170.8 | 3.64% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 9 | 288 | 59.173 | 205.5 | 2.43% | `k_gated_norm_apply_batch_f32` |
| 10 | 204 | 51.327 | 251.6 | 2.10% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 11 | 304 | 43.433 | 142.9 | 1.78% | `k_rmsnorm_batch_f32` |
| 12 | 1,022 | 36.140 | 35.4 | 1.48% | `k_f32_to_f16` |
| 13 | 382 | 31.743 | 83.1 | 1.30% | `volta_s884gemm_128x128_ldg8_f2f_tn` |
| 14 | 78 | 24.238 | 310.7 | 0.99% | `volta_s884gemm_fp16_256x128_ldg8_tn` |
| 15 | 1,248 | 21.883 | 17.5 | 0.90% | `k_radix2k_hist_batch` |
| 16 | 48 | 20.870 | 434.8 | 0.86% | `k_ssm_conv1d_silu_batch_par_f32` |
| 17 | 56 | 19.833 | 354.2 | 0.81% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=14, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 18 | 256 | 17.132 | 66.9 | 0.70% | `volta_sgemm_128x32_tn` |
| 19 | 32 | 14.846 | 463.9 | 0.61% | `volta_s884gemm_fp16_64x128_ldg8_tn` |
| 20 | 126 | 13.651 | 108.3 | 0.56% | `[CUDA memcpy DtoD]` |
| 21 | 32 | 13.356 | 417.4 | 0.55% | `k_transpose_th_to_ht_f32_to_f16` |
| 22 | 64 | 12.792 | 199.9 | 0.52% | `k_rope_yarn_batch_f32` |
| 23 | 16 | 12.762 | 797.6 | 0.52% | `k_concat_qcur_ht_to_th_f32` |
| 24 | 48 | 12.756 | 265.7 | 0.52% | `k_mul_sigmoid_scale_f32` |
| 25 | 48 | 12.467 | 259.7 | 0.51% | `k_rmsnorm_heads_f32` |
| 26 | 48 | 12.433 | 259.0 | 0.51% | `k_gdn_qk_l2norm_batch_f32` |
| 27 | 62 | 11.813 | 190.5 | 0.48% | `k_moe_group_tokens_gpu` |
| 28 | 176 | 9.921 | 56.4 | 0.41% | `volta_s884gemm_fp16_64x64_ldg8_nn` |
| 29 | 1,248 | 9.048 | 7.2 | 0.37% | `k_radix2k_pick_batch` |
| 30 | 256 | 8.080 | 31.6 | 0.33% | `k_dequant_kv_q8_to_f16` |
| 31 | 62 | 7.745 | 124.9 | 0.32% | `k_moe_sigmoid_topk_batch_f32` |
| 32 | 112 | 6.906 | 61.7 | 0.28% | `volta_s884gemm_fp16_128x128_ldg8_tn` |
| 33 | 128 | 5.589 | 43.7 | 0.23% | `cutlass::Kernel2<cutlass_70_wmma_tensorop_s161616gemm_f16_32x32_64x2_tn_align8>` |
| 34 | 256 | 4.909 | 19.2 | 0.20% | `k_mla_softmax_to_f16_fast` |
| 35 | 16 | 4.483 | 280.2 | 0.18% | `k_split_q_mla_batch_f32` |
| 36 | 64 | 4.158 | 65.0 | 0.17% | `k_swiglu_clamp_f32` |
| 37 | 16 | 4.152 | 259.5 | 0.17% | `k_vb_gate_ht_to_th_f32` |
| 38 | 80 | 3.456 | 43.2 | 0.14% | `volta_s884gemm_fp16_128x256_ldg8_tn` |
| 39 | 416 | 3.203 | 7.7 | 0.13% | `k_radix2k_emit_gt_batch` |
| 40 | 416 | 2.805 | 6.7 | 0.11% | `k_radix2k_emit_eq_batch` |
| 41 | 16 | 2.352 | 147.0 | 0.10% | `k_store_kv_batch_q8` |
| 42 | 56 | 1.987 | 35.5 | 0.08% | `volta_s884gemm_fp16_128x64_ldg8_nn` |
| 43 | 62 | 1.500 | 24.2 | 0.06% | `k_moe_build_tiles_bm64` |
| 44 | 416 | 1.309 | 3.1 | 0.05% | `k_radix2k_init_batch` |
| 45 | 16 | 1.183 | 73.9 | 0.05% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=6, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 46 | 288 | 0.719 | 2.5 | 0.03% | `k_silu_inplace_f32` |
| 47 | 24 | 0.653 | 27.2 | 0.03% | `volta_s884gemm_fp16_128x128_ldg8_nn` |
| 48 | 48 | 0.528 | 11.0 | 0.02% | `k_gdn_exp_gate_beta_batch_f32` |
| 49 | 415 | 0.503 | 1.2 | 0.02% | `[CUDA memset]` |
| 50 | 16 | 0.442 | 27.6 | 0.02% | `k_split_kv_raw_batch_f32` |
| 51 | 1 | 0.391 | 390.9 | 0.02% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 52 | 2 | 0.210 | 105.1 | 0.01% | `k_embed_batch_q4k_f32` |
| 53 | 48 | 0.120 | 2.5 | 0.00% | `k_ssm_conv1d_update_state_f32` |
| 54 | 16 | 0.083 | 5.2 | 0.00% | `k_scale_inplace_f32` |
| 55 | 1 | 0.005 | 5.0 | 0.00% | `k_rmsnorm_gate_up_f32` |
| 56 | 1 | 0.004 | 4.0 | 0.00% | `k_argmax_pass1_f32` |
| 57 | 1 | 0.003 | 3.3 | 0.00% | `k_softcap_f32` |
| 58 | 1 | 0.003 | 3.2 | 0.00% | `k_gated_norm_down_apply_vec4_f32` |
| 59 | 1 | 0.002 | 2.5 | 0.00% | `k_argmax_pass2_f32` |
| 60 | 1 | 0.002 | 2.3 | 0.00% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 61 | 1 | 0.002 | 2.1 | 0.00% | `[CUDA memcpy DtoH]` |

## Decode (64 tok, B=1) — 40 unique kernels, 62,976 launches (984.0/tok), 457.06 ms (7.142 ms/tok)

| # | Calls | Calls/tok | Total (ms) | ms/tok | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 7,040 | 110.0 | 75.644 | 1.1819 | 10.7 | 16.55% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=0>` |
| 2 | 1,984 | 31.0 | 54.444 | 0.8507 | 27.4 | 11.91% | `k_moe_q4k_gate_up_swiglu_9exp_f32` |
| 3 | 896 | 14.0 | 48.021 | 0.7503 | 53.6 | 10.51% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 4 | 9,280 | 145.0 | 37.944 | 0.5929 | 4.1 | 8.30% | `k_rmsnorm_gate_up_f32` |
| 5 | 512 | 8.0 | 37.203 | 0.5813 | 72.7 | 8.14% | `k_mla_sparse_attn_splitk_4h_q8` |
| 6 | 960 | 15.0 | 27.292 | 0.4264 | 28.4 | 5.97% | `k_moe_down_combine_9exp_f32<int=14, int=14>` |
| 7 | 9,280 | 145.0 | 26.729 | 0.4176 | 2.9 | 5.85% | `k_gated_norm_down_apply_vec4_f32` |
| 8 | 1,024 | 16.0 | 22.038 | 0.3443 | 21.5 | 4.82% | `k_moe_down_combine_9exp_q4k_u4_f32` |
| 9 | 1,984 | 31.0 | 17.805 | 0.2782 | 9.0 | 3.90% | `k_moe_sigmoid_topk_warp_f32` |
| 10 | 1,024 | 16.0 | 14.354 | 0.2243 | 14.0 | 3.14% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=1>` |
| 11 | 1,984 | 31.0 | 9.925 | 0.1551 | 5.0 | 2.17% | `k_moe_router_gemv_192b_f32` |
| 12 | 1,536 | 24.0 | 9.406 | 0.1470 | 6.1 | 2.06% | `k_gdn_step_1tok_direct_f32` |
| 13 | 1,536 | 24.0 | 9.178 | 0.1434 | 6.0 | 2.01% | `k_gdn_alpha_beta_q4k_fused_f32` |
| 14 | 3,648 | 57.0 | 6.396 | 0.0999 | 1.8 | 1.40% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 15 | 2,048 | 32.0 | 6.349 | 0.0992 | 3.1 | 1.39% | `k_rope_yarn_f32` |
| 16 | 512 | 8.0 | 5.865 | 0.0916 | 11.5 | 1.28% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 17 | 512 | 8.0 | 5.243 | 0.0819 | 10.2 | 1.15% | `k_mla_kb_absorb_concat_q5_0_f32` |
| 18 | 1,984 | 31.0 | 4.948 | 0.0773 | 2.5 | 1.08% | `k_quantize_q8_1_batch_f32` |
| 19 | 512 | 8.0 | 4.589 | 0.0717 | 9.0 | 1.00% | `k_mla_vb_gate_q4_k_f32` |
| 20 | 1,536 | 24.0 | 3.642 | 0.0569 | 2.4 | 0.80% | `k_ssm_conv1d_silu_f32` |
| 21 | 2,048 | 32.0 | 3.614 | 0.0565 | 1.8 | 0.79% | `k_radix_pick_bin` |
| 22 | 2,048 | 32.0 | 3.518 | 0.0550 | 1.7 | 0.77% | `k_radix_hist` |
| 23 | 1,536 | 24.0 | 3.515 | 0.0549 | 2.3 | 0.77% | `k_gdn_rmsnorm_gate_f32` |
| 24 | 512 | 8.0 | 3.447 | 0.0539 | 6.7 | 0.75% | `k_indexer_relu_wsum_f32` |
| 25 | 1,536 | 24.0 | 2.962 | 0.0463 | 1.9 | 0.65% | `k_gdn_qk_l2norm_batch_f32` |
| 26 | 512 | 8.0 | 2.894 | 0.0452 | 5.7 | 0.63% | `k_mla_sparse_attn_merge_f32` |
| 27 | 1,024 | 16.0 | 1.805 | 0.0282 | 1.8 | 0.39% | `k_f32_to_f16` |
| 28 | 512 | 8.0 | 1.352 | 0.0211 | 2.6 | 0.30% | `k_rmsnorm_f32` |
| 29 | 512 | 8.0 | 1.107 | 0.0173 | 2.2 | 0.24% | `k_store_kv_q8` |
| 30 | 512 | 8.0 | 1.021 | 0.0160 | 2.0 | 0.22% | `k_radix_emit_gt` |
| 31 | 512 | 8.0 | 0.992 | 0.0155 | 1.9 | 0.22% | `k_radix_emit_eq` |
| 32 | 512 | 8.0 | 0.911 | 0.0142 | 1.8 | 0.20% | `k_scale_inplace_f32` |
| 33 | 512 | 8.0 | 0.894 | 0.0140 | 1.7 | 0.20% | `k_split_q_mla_f32` |
| 34 | 512 | 8.0 | 0.705 | 0.0110 | 1.4 | 0.15% | `k_radix_init` |
| 35 | 64 | 1.0 | 0.423 | 0.0066 | 6.6 | 0.09% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, float, bool=0>` |
| 36 | 64 | 1.0 | 0.255 | 0.0040 | 4.0 | 0.06% | `k_argmax_pass1_f32` |
| 37 | 64 | 1.0 | 0.215 | 0.0034 | 3.4 | 0.05% | `k_softcap_f32` |
| 38 | 64 | 1.0 | 0.168 | 0.0026 | 2.6 | 0.04% | `k_argmax_pass2_f32` |
| 39 | 64 | 1.0 | 0.156 | 0.0024 | 2.4 | 0.03% | `k_swiglu_clamp_f32` |
| 40 | 64 | 1.0 | 0.096 | 0.0015 | 1.5 | 0.02% | `[CUDA memcpy DtoH]` |

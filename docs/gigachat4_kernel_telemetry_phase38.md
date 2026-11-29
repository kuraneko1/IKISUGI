# GigaChat4 Kernel Telemetry (58f490e1a)

- **Query**: `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp` (MTP=OFF, temp=0)
- **Production CUDA-Graph**: `prefill: 10240 tok in 2397.3 ms (4271.52 tok/s) | decode: 64 tok in 484.5 ms (132.10 tok/s)`

## Prefill (10,240 tok) — 62 unique kernels, 10,825 launches, 2369.33 ms GPU

| # | Calls | Total (ms) | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|:---|
| 1 | 416 | 455.579 | 1095.1 | 19.23% | `k_flash_mla_sparse_wmma_q8` |
| 2 | 62 | 400.862 | 6465.5 | 16.92% | `k_moe_prefill_gu_swiglu_hmma_q4k` |
| 3 | 214 | 310.117 | 1449.1 | 13.09% | `cutlass::Kernel2<cutlass_70_tensorop_s884gemm_f16_128x128_tn_align8>` |
| 4 | 30 | 164.934 | 5497.8 | 6.96% | `k_moe_prefill_down_hmma<int=14>` |
| 5 | 32 | 130.180 | 4068.1 | 5.49% | `k_moe_prefill_down_hmma<int=12>` |
| 6 | 416 | 129.798 | 312.0 | 5.48% | `k_flash_indexer_wmma_f16` |
| 7 | 48 | 90.601 | 1887.5 | 3.82% | `k_gdn_chunk64_wy_prep` |
| 8 | 520 | 88.877 | 170.9 | 3.75% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 9 | 48 | 69.096 | 1439.5 | 2.92% | `k_gdn_chunk64_state_recur` |
| 10 | 288 | 59.187 | 205.5 | 2.50% | `k_gated_norm_apply_batch_f32` |
| 11 | 204 | 51.392 | 251.9 | 2.17% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 12 | 304 | 43.266 | 142.3 | 1.83% | `k_rmsnorm_batch_f32` |
| 13 | 1,022 | 36.149 | 35.4 | 1.53% | `k_f32_to_f16` |
| 14 | 382 | 31.920 | 83.6 | 1.35% | `volta_s884gemm_128x128_ldg8_f2f_tn` |
| 15 | 78 | 24.303 | 311.6 | 1.03% | `volta_s884gemm_fp16_256x128_ldg8_tn` |
| 16 | 1,248 | 21.877 | 17.5 | 0.92% | `k_radix2k_hist_batch` |
| 17 | 48 | 20.858 | 434.5 | 0.88% | `k_ssm_conv1d_silu_batch_par_f32` |
| 18 | 56 | 19.815 | 353.8 | 0.84% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=14, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 19 | 256 | 17.168 | 67.1 | 0.72% | `volta_sgemm_128x32_tn` |
| 20 | 32 | 14.728 | 460.2 | 0.62% | `volta_s884gemm_fp16_64x128_ldg8_tn` |
| 21 | 126 | 13.656 | 108.4 | 0.58% | `[CUDA memcpy DtoD]` |
| 22 | 32 | 13.350 | 417.2 | 0.56% | `k_transpose_th_to_ht_f32_to_f16` |
| 23 | 16 | 12.809 | 800.5 | 0.54% | `k_concat_qcur_ht_to_th_f32` |
| 24 | 64 | 12.788 | 199.8 | 0.54% | `k_rope_yarn_batch_f32` |
| 25 | 48 | 12.758 | 265.8 | 0.54% | `k_mul_sigmoid_scale_f32` |
| 26 | 48 | 12.459 | 259.6 | 0.53% | `k_rmsnorm_heads_f32` |
| 27 | 48 | 12.429 | 258.9 | 0.52% | `k_gdn_qk_l2norm_batch_f32` |
| 28 | 62 | 11.812 | 190.5 | 0.50% | `k_moe_group_tokens_gpu` |
| 29 | 176 | 9.920 | 56.4 | 0.42% | `volta_s884gemm_fp16_64x64_ldg8_nn` |
| 30 | 1,248 | 9.042 | 7.2 | 0.38% | `k_radix2k_pick_batch` |
| 31 | 256 | 8.081 | 31.6 | 0.34% | `k_dequant_kv_q8_to_f16` |
| 32 | 62 | 7.735 | 124.8 | 0.33% | `k_moe_sigmoid_topk_batch_f32` |
| 33 | 112 | 6.937 | 61.9 | 0.29% | `volta_s884gemm_fp16_128x128_ldg8_tn` |
| 34 | 128 | 5.664 | 44.3 | 0.24% | `cutlass::Kernel2<cutlass_70_wmma_tensorop_s161616gemm_f16_32x32_64x2_tn_align8>` |
| 35 | 256 | 4.913 | 19.2 | 0.21% | `k_mla_softmax_to_f16_fast` |
| 36 | 16 | 4.484 | 280.3 | 0.19% | `k_split_q_mla_batch_f32` |
| 37 | 64 | 4.159 | 65.0 | 0.18% | `k_swiglu_clamp_f32` |
| 38 | 16 | 4.152 | 259.5 | 0.18% | `k_vb_gate_ht_to_th_f32` |
| 39 | 80 | 3.454 | 43.2 | 0.15% | `volta_s884gemm_fp16_128x256_ldg8_tn` |
| 40 | 416 | 3.192 | 7.7 | 0.13% | `k_radix2k_emit_gt_batch` |
| 41 | 416 | 2.800 | 6.7 | 0.12% | `k_radix2k_emit_eq_batch` |
| 42 | 16 | 2.353 | 147.1 | 0.10% | `k_store_kv_batch_q8` |
| 43 | 56 | 1.986 | 35.5 | 0.08% | `volta_s884gemm_fp16_128x64_ldg8_nn` |
| 44 | 62 | 1.501 | 24.2 | 0.06% | `k_moe_build_tiles_bm64` |
| 45 | 416 | 1.328 | 3.2 | 0.06% | `k_radix2k_init_batch` |
| 46 | 16 | 1.180 | 73.7 | 0.05% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=6, strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::H16, bool=0>` |
| 47 | 288 | 0.707 | 2.5 | 0.03% | `k_silu_inplace_f32` |
| 48 | 24 | 0.655 | 27.3 | 0.03% | `volta_s884gemm_fp16_128x128_ldg8_nn` |
| 49 | 48 | 0.526 | 11.0 | 0.02% | `k_gdn_exp_gate_beta_batch_f32` |
| 50 | 415 | 0.523 | 1.3 | 0.02% | `[CUDA memset]` |
| 51 | 16 | 0.441 | 27.6 | 0.02% | `k_split_kv_raw_batch_f32` |
| 52 | 1 | 0.390 | 390.0 | 0.02% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 53 | 2 | 0.209 | 104.6 | 0.01% | `k_embed_batch_q4k_f32` |
| 54 | 48 | 0.120 | 2.5 | 0.01% | `k_ssm_conv1d_update_state_f32` |
| 55 | 16 | 0.082 | 5.1 | 0.00% | `k_scale_inplace_f32` |
| 56 | 1 | 0.010 | 9.7 | 0.00% | `k_argmax_pass2_f32` |
| 57 | 1 | 0.005 | 5.2 | 0.00% | `k_rmsnorm_gate_up_f32` |
| 58 | 1 | 0.004 | 4.0 | 0.00% | `k_argmax_pass1_f32` |
| 59 | 1 | 0.003 | 3.3 | 0.00% | `k_softcap_f32` |
| 60 | 1 | 0.003 | 3.2 | 0.00% | `k_gated_norm_down_apply_vec4_f32` |
| 61 | 1 | 0.002 | 2.3 | 0.00% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 62 | 1 | 0.002 | 2.0 | 0.00% | `[CUDA memcpy DtoH]` |

## Decode (64 tok, B=1) — 36 unique kernels, 57,856 launches (904.0/tok), 458.90 ms (7.170 ms/tok)

| # | Calls | Calls/tok | Total (ms) | ms/tok | Avg (us) | Share | Kernel |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 7,040 | 110.0 | 75.433 | 1.1786 | 10.7 | 16.44% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=0>` |
| 2 | 1,984 | 31.0 | 54.474 | 0.8511 | 27.5 | 11.87% | `k_moe_q4k_gate_up_swiglu_9exp_f32` |
| 3 | 896 | 14.0 | 47.997 | 0.7500 | 53.6 | 10.46% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q6_k_mmvq_kernel<bool=0>` |
| 4 | 9,280 | 145.0 | 37.447 | 0.5851 | 4.0 | 8.16% | `k_rmsnorm_gate_up_f32` |
| 5 | 512 | 8.0 | 37.146 | 0.5804 | 72.6 | 8.09% | `k_mla_sparse_attn_splitk_4h_q8` |
| 6 | 960 | 15.0 | 27.192 | 0.4249 | 28.3 | 5.93% | `k_moe_down_combine_9exp_f32<int=14, int=14>` |
| 7 | 9,280 | 145.0 | 26.689 | 0.4170 | 2.9 | 5.82% | `k_gated_norm_down_apply_vec4_f32` |
| 8 | 1,024 | 16.0 | 22.108 | 0.3454 | 21.6 | 4.82% | `k_moe_down_combine_9exp_q4k_u4_f32` |
| 9 | 1,984 | 31.0 | 18.277 | 0.2856 | 9.2 | 3.98% | `k_moe_sigmoid_topk_warp_f32` |
| 10 | 1,024 | 16.0 | 14.157 | 0.2212 | 13.8 | 3.09% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_q4_k_mmvq_kernel<bool=1>` |
| 11 | 512 | 8.0 | 11.755 | 0.1837 | 23.0 | 2.56% | `k_gvr_exact_topk_single_cta` |
| 12 | 1,984 | 31.0 | 9.936 | 0.1552 | 5.0 | 2.17% | `k_moe_router_gemv_192b_f32` |
| 13 | 1,536 | 24.0 | 9.502 | 0.1485 | 6.2 | 2.07% | `k_gdn_step_1tok_direct_f32` |
| 14 | 1,536 | 24.0 | 9.143 | 0.1429 | 6.0 | 1.99% | `k_gdn_alpha_beta_q4k_fused_f32` |
| 15 | 2,048 | 32.0 | 6.387 | 0.0998 | 3.1 | 1.39% | `k_rope_yarn_f32` |
| 16 | 3,648 | 57.0 | 6.379 | 0.0997 | 1.7 | 1.39% | `strata::kernels::_GLOBAL__N__34166b9e_14_native_mmvq_cu_30eb090c::native_quantize_q8_1_kernel` |
| 17 | 512 | 8.0 | 5.917 | 0.0924 | 11.6 | 1.29% | `volta_s884gemm_fp16_64x64_ldg8_tn` |
| 18 | 512 | 8.0 | 5.245 | 0.0820 | 10.2 | 1.14% | `k_mla_kb_absorb_concat_q5_0_f32` |
| 19 | 1,984 | 31.0 | 4.888 | 0.0764 | 2.5 | 1.07% | `k_quantize_q8_1_batch_f32` |
| 20 | 512 | 8.0 | 4.593 | 0.0718 | 9.0 | 1.00% | `k_mla_vb_gate_q4_k_f32` |
| 21 | 1,536 | 24.0 | 3.726 | 0.0582 | 2.4 | 0.81% | `k_gdn_rmsnorm_gate_f32` |
| 22 | 1,536 | 24.0 | 3.640 | 0.0569 | 2.4 | 0.79% | `k_ssm_conv1d_silu_f32` |
| 23 | 512 | 8.0 | 3.569 | 0.0558 | 7.0 | 0.78% | `k_indexer_relu_wsum_f32` |
| 24 | 1,536 | 24.0 | 2.957 | 0.0462 | 1.9 | 0.64% | `k_gdn_qk_l2norm_batch_f32` |
| 25 | 512 | 8.0 | 2.941 | 0.0460 | 5.7 | 0.64% | `k_mla_sparse_attn_merge_f32` |
| 26 | 1,024 | 16.0 | 1.747 | 0.0273 | 1.7 | 0.38% | `k_f32_to_f16` |
| 27 | 512 | 8.0 | 1.351 | 0.0211 | 2.6 | 0.29% | `k_rmsnorm_f32` |
| 28 | 512 | 8.0 | 1.103 | 0.0172 | 2.2 | 0.24% | `k_store_kv_q8` |
| 29 | 512 | 8.0 | 0.983 | 0.0154 | 1.9 | 0.21% | `k_scale_inplace_f32` |
| 30 | 512 | 8.0 | 0.904 | 0.0141 | 1.8 | 0.20% | `k_split_q_mla_f32` |
| 31 | 64 | 1.0 | 0.428 | 0.0067 | 6.7 | 0.09% | `strata::kernels::_GLOBAL__N__6b0bbfbb_15_dequant_bf16_cu_b8976c89::dequant_kernel<int=12, float, bool=0>` |
| 32 | 64 | 1.0 | 0.265 | 0.0041 | 4.1 | 0.06% | `k_argmax_pass1_f32` |
| 33 | 64 | 1.0 | 0.215 | 0.0034 | 3.4 | 0.05% | `k_softcap_f32` |
| 34 | 64 | 1.0 | 0.157 | 0.0025 | 2.5 | 0.03% | `k_swiglu_clamp_f32` |
| 35 | 64 | 1.0 | 0.153 | 0.0024 | 2.4 | 0.03% | `k_argmax_pass2_f32` |
| 36 | 64 | 1.0 | 0.091 | 0.0014 | 1.4 | 0.02% | `[CUDA memcpy DtoH]` |

# Mistral 5 Nano (95B-A7B): Voltamaxxing Technique Port & A/B Evaluation on Tesla V100-32GB (Issue #32)

![Mistral 5 Voltamaxxing V100 Benchmark](bench-v100-mistral5-voltamaxxing.svg)

## Environment
- **Host**: Z170 (Intel Core i7-6700K 4C/8T, 62 GiB DDR4)
- **GPU**: Tesla V100-PCIE-32GB (`sm_70`, 900 GB/s HBM2, Volta Tensor Cores `HMMA.884.F32.F32`)
- **CLI Flags Added**: `--scaled-f16`, `--gpu-verify`, `--moe-qgemm-ref`, `--logits-chunk <V>`

## 1. Activation Buffer FP16 Classification (Range, Outlier Risk & Bandwidth Impact)

| Activation Buffer | Shape (1K Chunk) | Value Range & Outlier Risk | Policy | Rationale & Measured Effect |
|---|---|---|---|---|
| `d_R` (Wide Residual 3-stream) | `[T, 3, 3072]` (`36 MiB`) | Unbounded multi-layer residual accumulation; high drift/overflow risk | **Keep FP32** | Already fused in-register via `wr_write_and_read_rms_kernel` |
| `d_router_logits` / `d_top_w` | `[T, 512]` / `[T, 10]` | Sigmoid + top-10 tie sensitivity can flip expert selection on 1-ULP FP16 drift | **Keep FP32** | Small footprint (`2 MiB`); preserves exact expert routing |
| `d_x`, `d_rx`, `d_sx`, `d_routed_lat_n` | `[T, 3072]` / `[T, 768]` | Post-RMSNorm (`inv * w`), typically `O(1)..O(100)` unless weight outliers spike | **FP16 GEMM input (`--scaled-f16` optional)** | `reuse_f16_in=true` shares single conversion across 6 GDP / 4 MQA / 2 MoE projections |
| `d_ffn_h` (Dense FFN & Shared Expert SqReLU) | `[T, 12288]` / `[T, 4096]` | Clamped `(16 * tanh(x/16))^2` bounded above by `[0, 256]`, but small `|x| < 7.8e-3` falls into FP16 subnormals (`< 6.1e-5`) | **Fused `sqrelu_f32_to_f16_kernel` (`--scaled-f16` rescues subnormals)** | **`2.22×` faster** (`213.1 → 95.8 us` at `FD=12288`, `0` bit-diffs); now fused across all Dense FFN, MoE Shared, and MTP prefill layers |
| `d_moe_x_f16` (Routed MoE gathered latent) | `[10T, 768]` (`15 MiB`) | Unclamped linear output `d_rx @ down_proj`; vulnerable to both `>65504` spikes and `<6.1e-5` subnormals | **FP16 + `--scaled-f16` (`d_moe_x_exp`)** | `moe_gather_scaled_f16_kernel` shifts each row peak to `[4096, 8192)` and unscales in `mxfp4_moe_grouped_wmma_kernel<true>` epilogue |
| `d_moe_h_f16` (Routed MoE W1+SqReLU) | `[16384, 4096]` (`128 MiB`) | Clamped `[0, 256]` directly inside WMMA W1 epilogue | **Native FP16** | `2×` HBM2 bandwidth reduction vs FP32 intermediate |
| `d_logits` (Vocabulary projection) | `[4, 262144]` (`4.0 MiB`) | Softmax/argmax sensitive to saturation | **FP32 tiled via `--logits-chunk`** | `--logits-chunk 16384` shrinks `d_logits` `16×` (`4.0 MiB → 256 KiB`) with `0` greedy mismatches |

## 2. Power-of-2 Row-Scaled FP16 Packing + Selective FP64 FMA Repair (`--scaled-f16`)

`pack_scaled_f16_rows_kernel` and `moe_gather_scaled_f16_kernel` select an exact power-of-2 exponent shift `shift = clamp(ilogbf(row_max) - 12, -126, 127)` per row so `max_c |x[r, c] * 2^{-shift}|` lands strictly inside `[4096, 8192)`. Because `2^{-shift}` has an exact zero-mantissa IEEE-754 representation, scaling introduces zero mantissa rounding, eliminates FP16 overflow up to `3.4e38`, and eliminates subnormal precision loss down to `1e-38`. Any row exhibiting non-finite input, FP16 round-trip failure, or post-GEMM overflow (`0x4000` flag in `d_row_exp`) is zero-masked during the Tensor Core GEMM (preventing NaN tile pollution) and selectively recomputed in IEEE-754 FP64 FMA by `repair_corrupted_rows_f64_f16w_kernel`.

| Test Row Regime (`M=256, K=3072, N=4096` vs CPU FP64 Reference) | Raw Clamped FP16 Relative Error | **`--scaled-f16` + FP64 Repair Relative Error** |
|---|---:|---:|
| Subnormal regime (`scale = 1e-8`) | `1.012e+00` (flushed to 0) | **`2.088e-04`** |
| Above FP16 max (`scale = 2.5e5 > 65504`) | `8.069e-01` (clipped) | **`2.125e-04`** |
| Extreme outlier (`scale = 1.0e18`) | `1.000e+00` (clipped) | **`2.174e-04`** |
| Normal regime (`scale = 1.0`) | `2.313e-04` | **`2.313e-04`** |
| Corrupted row (`0x4000` -> selective FP64 FMA repair) | — | **`2.628e-08`** (`repaired_rows = 1`) |

- **Healthy-Batch Latency (`M=256, K=3072, N=4096`, `0` corrupted rows)**: `135.41 us` (raw FP16) vs **`153.58 us`** (`--scaled-f16` + unscale + zero-op FP64 repair guard, `+13.4%` / `+18.2 us`).

## 3. 32-Byte GPU-Resident Verify State (`Mistral5VerifyState`, `--gpu-verify`)

`Mistral5VerifyState` (`static_assert(sizeof(Mistral5VerifyState) == 32)`) mirrors `voltamaxxing`'s `vm_step_state` ABI completely on device memory (`token_fnv1a`, `nonfinite_count`, `max_abs_bits`, `overflow_rows`, `step_count`, `expert_vram_hits`, `expert_ram_misses`, `repair_rows`):
- **Zero Host Sync & CUDA Graph Native**: `verify_inspect_and_hash_kernel` is captured directly inside `moe_route_exec`, `lm_head_greedy_exec`, and `verify_stage_exec`. For MTP greedy verification, accepted draft + bonus tokens equal the device prefix `d_argmax[0 .. n_accept]`, so `token_fnv1a` produces the exact same rolling 32-bit FNV-1a hash whether MTP is ON or OFF.
- **Measured V100 Overhead**: **`8.32 us`** per captured CUDA Graph replay (`fnv1a = 0x24b01105`, bitwise match against CPU reference across 64 steps).

## 4. QGEMM-TC (`vm_qgemm4_tc`) vs Mistral 5 Grouped WMMA A/B Benchmark

We implemented `mxfp4_qgemm4_tc_ref_kernel` (`--moe-qgemm-ref`: `M=64, N=64, K=32`, 4 warps `2×2` WMMA `16×16×16` unpacking MXFP4 group-32 blocks directly into FP16 shared memory `sB[64][40]`) alongside `mxfp4_moe_grouped_wmma_kernel` (`M=32, N=128, K=256`, 8 warps staging 8 blocks/row via coalesced warp loads into odd-strided `sRaw[128][35]` + 1-cycle Volta PTX `prmt.b32`).

| Tokens / Expert (`32` Experts, `LD=768, FE=4096`, `W1+SqReLU+W2`) | `vm_qgemm4_tc` (`64×64×32`) | **Mistral 5 (`32×128×256` `sRaw` + `prmt.b32`)** | Speedup | Relative Diff |
|---:|---:|---:|---:|---:|
| `cnt = 16` (sparse MoE) | `1,268.6 us` (`5.08 TFLOPS`) | **`694.6 us` (`9.28 TFLOPS`)** | **`1.83×`** | `0.00e+00` |
| `cnt = 20` (**1K prefill mean**: `1024×10/512`) | `1,276.2 us` (`6.31 TFLOPS`) | **`709.6 us` (`11.35 TFLOPS`)** | **`1.80×`** | `0.00e+00` |
| `cnt = 32` (`1.6K` prefill mean) | `1,203.4 us` (`10.71 TFLOPS`) | **`681.0 us` (`18.92 TFLOPS`)** | **`1.77×`** | `0.00e+00` |
| `cnt = 64` (`4K` slab mean) | `1,253.7 us` (`20.56 TFLOPS`) | **`1,203.4 us` (`21.41 TFLOPS`)** | **`1.04×`** | `0.00e+00` |

**Conclusion**: Keep `mxfp4_moe_grouped_wmma_kernel` (`32×128×256`) as the default and retain `--moe-qgemm-ref` for A/B testing. At realistic 512-expert top-10 routing densities (`cnt = 16..32`), `M_TILE=32` avoids 50% empty-row padding waste in `M_TILE=64`, while `K_TILE=256` coalesced `sRaw[128][35]` staging avoids unaligned 17-byte global reads and halves `K`-loop barrier frequency.

## 5. Additional Voltamaxxing Ports (`rmsnorm` 2-Stage `float4` & Chunked Logits)
- **2-Stage Register-Cached `float4` RMSNorm (`rows >= 256`)**: Eliminates the second HBM2 read pass in `rmsnorm_kernel` for `D <= 3072`, cutting `T=4096, D=3072` V100 latency from `159.60 us` to **`105.21 us` (`1.52×` faster**, `max_abs_diff = 9.54e-7`).
- **Chunked Greedy Logits + Argmax (`--logits-chunk <V>`)**: `argmax_f32_chunk_kernel` tiles `d_lm_head` (`V = 262,144`) on GPU with CUDA Graph compatibility, reducing `d_logits` (`T = 4` MTP verify) from `4.0 MiB` to **`256 KiB` (`16×` reduction at `--logits-chunk 16384`)** with `0` token mismatches (including cross-chunk tie-breaking).

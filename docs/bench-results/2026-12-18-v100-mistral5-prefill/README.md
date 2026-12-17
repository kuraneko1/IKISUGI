# Mistral 5 Nano (95B-A7B) Prefill Optimization on Tesla V100-32GB (Issues #17 & #18)

![Mistral 5 V100 Prefill Benchmark](bench-v100-mistral5-prefill.svg)

## Environment & Configuration
- **Host**: Z170 (Intel Core i7-6700K 4C/8T, 62 GiB DDR4, `ulimit -l = 8 GiB`, SATA SSD 463 MB/s)
- **GPU**: Tesla V100-PCIE-32GB (`sm_70`, 31.73 GiB VRAM, 900 GB/s HBM2, PCIe Gen3 x16 ~11.5 GB/s H2D)
- **Model**: `NemoChonk.Nano.95BA7B.FP16-MXFP4.gguf` (58.82 GiB, 28 MoE layers × 512 experts, top-10, 32 GDP + 8 NoPE MQA/DSA, MTP depth 3, Pixtral Vision ON)
- **Memory Layout**: Dense+LMHead `11.07 GiB` | KV+State `0.85 GiB` | V100 Expert Cache `16.88 GiB` (`5,424 / 14,848 = 36.5%`) | Host RAM Experts `29.33 GiB` (`9,424`, of which `1,800` / `5.60 GiB` pinned via `cudaHostRegister`; `1,200` tail VRAM slots backed up for Phase-Split elasticity)

## Implemented Upgrades (Zero Accuracy Degradation)
1. **Fused MXFP4→FP16 `nvcuda::wmma` Persistent Grouped MoE GEMM (`sm_70`)**: Replaced per-expert `mxfp4_dequant_to_f16_kernel` + `cublasGemmEx` + `sqrelu_f32_to_f16_kernel` with 2 persistent kernels (`W1+SqReLU`, `W2`), eliminating `360.8 GB/chunk` of FP16 weight VRAM round-trips and cutting kernel launches by `32.3×` (`49,656 → 1,535`).
2. **Prompt-Adaptive Large Prefill Slabs (`{1024, 4096, 8192}`) + Phase-Split VRAM Elasticity**: `enter_prefill_slab()` / `exit_prefill_slab()` borrows tail `d_expert_cache` slots into a zero-`cudaMalloc`, zero-OOM bump arena for `4K`/`8K` single-chunk prefill and restores them cleanly for decode.
3. **3-Buffer Staging Ring + `cudaHostRegister` (`5.60 GiB`) + Persistent `WaveCopyPool`**: Eliminated per-wave `std::thread` spawning (`~308×/chunk`), fixed wave compute/DMA overlap, and enabled direct zero-copy PCIe DMA for pinned RAM experts.
4. **96-Block 2-Thread/Col `gdp_scan_cols_kernel`**: Bit-exact FP32 (`max_abs_diff = 0.00000000`), `2.30×` faster across 32 GDP layers (`530.8 ms → 230.6 ms`).
5. **MTP Prefill Fix + Prefix Cache Reuse + Critical Safety Fixes**: Unified `mtp_forward` (`T >= 16`) onto the GPU TC+PCIe path (fixing a `10×` `d_moe_h` VRAM OOB write and 4-core CPU fallback), added `30.19 MiB` GDP state snapshot prefix reuse, and hardened router NaN / FP16 clamp / GGUF `EINTR` & bounds checks.

## Prefill Throughput Results (V100-32GB, MTP=ON, Vision=ON)

| Prompt Length | Baseline (Issue #17) | Phase 0 (MTP TC + WavePool) | **Phase 1+2 (Fused WMMA + Slab + Pin)** | Speedup vs Baseline |
|---:|---:|---:|---:|---:|
| ~281 tok (`277`) | `42.8 tok/s` (`6,565 ms`) | `68.2 tok/s` (`3,374 ms`) | **`93.5 tok/s`** (`2,962 ms`) | **`2.18×`** |
| ~1117 tok (`1095`) | `89.8 tok/s` (`12,439 ms`) | `200.1 tok/s` (`4,628 ms`, 926) | **`251.9 tok/s`** (`4,347 ms`, 1 slab) | **`2.81×`** |
| ~4096 tok (`4001`) | — | — | **`457.1 tok/s`** (`8,753 ms`, 1 slab) | — |
| ~4423 tok (`4322`) | `154.4 tok/s` (`28,646 ms`) | `213.6 tok/s` (`17,235 ms`, 3682) | **`463.9 tok/s`** (`9,317 ms`, 1 slab) | **`3.00×`** |
| ~7500 tok (`7350`) | — | — | **`471.9 tok/s`** (`15,576 ms`, 1 slab) | — |
| Multi-Turn Prefix Cache (`2227 → 2236`) | `5,863 ms` (full re-prefill) | `5,863 ms` | **`293.6 ms`** | **`20.0×`** |

## `nsys` Profile Comparison (1K Chunk, V100 `sm_70`)

| Metric | Phase 0 (Dequant + cuBLAS) | Phase 1+2 (Fused WMMA + Fast GDP) | Improvement |
|---|---:|---:|---:|
| MoE GPU Kernels (`dequant`+`GEMM`+`sqrelu`) | `~1,228 ms` | **`381.2 ms`** (`206` W1 + `206` W2) | **`3.22×`** |
| `gdp_scan_cols_kernel` (32 layers) | `530.8 ms` (`16.59 ms/L`) | **`230.6 ms`** (`7.21 ms/L`) | **`2.30×`** |
| Total GPU Kernel Time | `2,019 ms` | **`919 ms`** | **`2.20×`** |
| CUDA Kernel Launches / API Overhead | `49,656` (`817.0 ms`) | **`1,535` (`8.5 ms`)** | **`32.3×` fewer / `96×` faster** |
| PCIe Gen3 x16 H2D Floor (`28.16 GiB`) | `2,839.1 ms` | **`2,817.5 ms`** | **Physical PCIe floor** |

## Parity Verification (Zero Accuracy Degradation)
- **Standalone V100 Kernel Test**: `mxfp4_moe_grouped_wmma_kernel` relative error `2.15e-5` vs `mxfp4_dequant_to_f16` + `cublasGemmEx`; `gdp_scan_cols_kernel` `max_abs_diff = 0.00000000` (bit-exact FP32).
- **End-to-End Greedy (`temp=0`, MTP=ON)**: 100% character-identical output vs Phase 0 baseline; MTP acceptance rate unchanged at **`54.5%`**.
- **Vision (`/tmp/test_red_circle.png`, `temp=0`, MTP=ON)**: `"A red circle on a blue background."` (intact).

## Comparison with Inkling-2-Mini (Condition-Normalized)
- Inkling-2-Mini (RTX 4070, PCIe 4.0 x16, 128 experts, Q4_K_M mostly resident in 12 GB) reaches ~8,000 t/s at 8K because nearly all weights stay in VRAM.
- Mistral 5 Nano (95B-A7B, 512 experts, 58.82 GiB) on single V100-32GB streams `~28.2 GiB` of cold experts per chunk over PCIe Gen3 x16 (`~11.5 GB/s` → `2.63–2.82 s` physical floor). With GPU compute now cut to `919 ms` (`< 33%` of PCIe time) and 4K–8K prompts amortized into a single slab, single-V100 prefill now reaches `464–472 tok/s` (`3.0×` over baseline). Breaking `1,500–3,000 tok/s` requires eliminating the `28.2 GiB` PCIe wall via V100 + RTX 3090 2-GPU residency (`84.5–100%` VRAM).

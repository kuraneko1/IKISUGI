# IKISUGI

**IKISUGI** is a fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License) focused on high-speed native CUDA inference for **Qwen3.8-27B QSA v2** (48 Gated DeltaNet + 16 QSA v2 Sparse Attention layers) with **Tencent DFly2** block-parallel speculative decoding on NVIDIA Volta (`sm_70`, Tesla V100 / PG500-216 32GB) and newer GPUs.

> Original upstream Strata documentation is preserved in [`README_STRATA_UPSTREAM.md`](README_STRATA_UPSTREAM.md), and the original MIT License is preserved in [`LICENSE`](LICENSE).

## Highlights (`strata-qsa27b`)

- **Volta (`sm_70`) Tensor Core Prefill (`HMMA.884`)**:
  - `cublasGemmStridedBatchedEx` FP16 Tensor Core dense causal prefill attention (`p0 + T <= 2052`)
  - 16-token chunked WY Gated DeltaNet (GDN) prefill with `wmma::mma_sync` (`192`-CTA 4-tile recurrence) + parallel 4-tap causal Conv1D/SiLU/QK-L2Norm
  - Fused prefill `SwiGLU -> FP16` (`k_swiglu_f16`) and `sm_70` wide coalesced dequantization
- **Low-Latency Decode & Speculative Decoding (Exact MMVQ Default + Optional `--hmma` TC Verify)**:
  - Fork F4 Interleaved MMVQ (`T=2..4`), fused `SwiGLU + Q8_1`, cross-layer `Add + RMSNorm` fusion
  - BF16 GDN linear state (`144 -> 72 MB`) with FP32 internal recurrence, per-step BF16 state rounding across verify/commit for batch-boundary invariance, `__ldcs` streaming reads, and async side-stream `st_gdn` overlapping `commit_verify` behind next-round drafting
  - Single CUDA Graph capture for decode (`T=1`) and verify (`T=1..6`); deterministic radix QSA top-k selection (`>2048` ctx); default MMVQ verify (`--strict-greedy`) preserves exact greedy parity with plain `T=1` decode, while optional `--hmma` (and `--hmma-margin <f>`) enables FP16 Tensor Core verify
  - Native **Qwen3.8 Built-in MTP (`blk.64` Q6_K/Q8_0, `--mtp` / `--mtp-k 1..5`)** with zero external files (`+330 MB` VRAM, `~0.98 ms` per MTP layer step), exact `mtp_kv_only` prefill & verify KV sync, achieving up to **`67.53 tok/s` (`1.78x`)** on Volta
  - Native **Tencent DFly2** drafter (KV Share, Index Share, Gated Anchor Fusion, Intra-block Hidden Correction) with **Strata `hy4_spec`-style cost-model adaptive verify-length controller + exponential plain-decode back-off**

## Measured Benchmarks (Tesla PG500-216 / V100 32GB `sm_70`)

Model: `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf` (`ctx=32768`, QSA v2 ON, single GPU):

| Metric | `llama.cpp` (QSA v2, MTP OFF) | IKISUGI (`strata-qsa27b`, DFly2 OFF) | Delta |
| :--- | :--- | :--- | :--- |
| **Prefill `p=512`** | 575.2 tok/s | **750.8 tok/s** (`681.9 ms`) | **+30.5%** |
| **Prefill `p=2048` (`--chunk 1024`)** | — | **970.2 tok/s** (`2,110.9 ms`) | — |
| **Decode (short, `T=1`)** | 36.21 tok/s | **38.20 tok/s** | **+5.5%** |
| **Decode (`--dfly2`, Phase 4 ckpt)** | — | **42.66 avg / up to 53.32 tok/s** (`tau=3.00`) | **+12% avg / +40% peak** |
| **Decode (`--mtp-k 3`, Built-in `blk.64`)** | — | **57.08 avg / up to 67.53 tok/s** (`tau=3.58`) | **+51% avg / +78% peak** |

### 6-Prompt Speculative Decoding Suite (`ctx=8192`, Tesla PG500-216 `sm_70`)

| Prompt | Plain Decode | DFly2 (Phase 4) | Built-in MTP (`k=2`) | Built-in MTP (`k=3`) |
| :--- | :---: | :---: | :---: | :---: |
| **Code (BinSearch 128t)** | 38.04 tok/s | 53.32 (`tau=3.00`) | 65.33 (`tau=2.84`) | **67.53 tok/s** (`tau=3.58`, **1.78x**) |
| **Math (`<think>` 96t)** | 38.15 tok/s | 48.34 (`tau=2.85`) | 59.23 (`tau=2.75`) | **61.49 tok/s** (`tau=3.38`, **1.61x**) |
| **Reasoning Prime (`<think>` 96t)** | 37.94 tok/s | 39.02 (`tau=1.67`) | 55.39 (`tau=2.31`) | **55.45 tok/s** (`tau=2.62`, **1.46x**) |
| **Japanese Tech (NoThink 128t)** | 37.66 tok/s | 37.36 (`tau=1.42`) | **46.90 tok/s** (`tau=1.98`, **1.25x**) | 45.31 (`tau=2.04`) |
| **Japanese Python (NoThink 128t)** | 37.86 tok/s | 39.71 (`tau=1.72`) | 54.99 (`tau=2.37`) | **55.39 tok/s** (`tau=2.69`, **1.46x**) |
| **Japanese Culture (`<think>` 128t)** | 37.89 tok/s | 38.22 (`tau=1.63`) | 55.92 (`tau=2.33`) | **57.31 tok/s** (`tau=2.63`, **1.51x**) |
| **6-Prompt Mean** | **37.92 tok/s** | **42.66 tok/s (1.12x)** | **56.29 tok/s (1.48x)** | **57.08 tok/s (1.51x)** |

## Build & Usage (`sm_70`)

```bash
cmake -S engine -B engine/build-sm70 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build engine/build-sm70 --target strata-qsa27b -j$(nproc)

# Plain QSA v2 inference (default --chunk 1024)
./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --ctx 32768 --bench-pp 2048 --bench-tg 64

# With Built-in Qwen3.8 MTP speculative decoding (zero external files, +330 MB VRAM)
./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --mtp-k 3 --ctx 32768 --tokens 9707 -n 128 --profile

# With Tencent DFly2 speculative decoding (adaptive controller + back-off enabled by default)
./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --dfly2 best.safetensors --ctx 32768 --tokens 9707 -n 128 --profile
```

## Credits & Attributions

**IKISUGI** stands on the shoulders of the following open-source engines, training frameworks, and papers. Full per-component attributions are documented in **[`CREDITS.md`](CREDITS.md)**:

- **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** (MIT) — Upstream base engine, Fork F4 Interleaved MMVQ, `gigachat4` (Phases 39–56b), `inkling2`, and `hy4_spec.hip.h` adaptive verify controller + exponential back-off.
- **[ninfer-volta (`drcain1/ninfer-volta`)](https://github.com/drcain1/ninfer-volta)** — Volta (`sm_70`) V100 BF16 GDN state, async side-stream GDN commit overlap, `__ldcs` streaming reads, pinned host staging, CUDA Graph capture, and `HMMA.884` chunked GDN design principles.
- **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** (MIT) — Hy4-Flash DFly2 kernel architecture and Qwen3.8-27B 16-token chunked Tensor-Core GDN prompt prefill (`gdn_prompt.hpp`).
- **[Tencent DFly2 & AngelSpec (`Tencent/AngelSpec`)](https://github.com/Tencent/AngelSpec)** (Apache-2.0) & **[DFly2 Technical Report](https://arxiv.org/html/2611.34776v1)** — DFly2 block-parallel speculative decoding algorithm (KV Share, Index Share, Gated Anchor Fusion, Hidden Correction).
- **[Tencent Hunyuan Hy4-Flash (`Tencent-Hunyuan/Hy4-flash`)](https://github.com/Tencent-Hunyuan/Hy4-flash)** & **[Hy4 (`Tencent-Hunyuan/Hy4`)](https://github.com/Tencent-Hunyuan/Hy4)** — Flagship DFly2 sparse-attention production design.
- **[vLLM (`vllm-project/vllm`)](https://github.com/vllm-project/vllm)** (Apache-2.0) & **[SGLang (`sgl-project/sglang`)](https://github.com/sgl-project/sglang)** (Apache-2.0) — Production `dfly` / `DFLY` serving semantics and lossless verification contracts.
- **[llama.cpp (`ggml-org/llama.cpp`)](https://github.com/ggml-org/llama.cpp)** (MIT) — GGUF quantization formats (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_1`) and QSA v2 reference baseline.
- **[flash-linear-attention (`fla-org/flash-linear-attention`)](https://github.com/fla-org/flash-linear-attention)** (MIT) — Chunked WY Gated DeltaNet formulation.
- **DSpark** — Confidence-scheduled dynamic drafting threshold.

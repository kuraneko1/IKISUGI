# Papers, Algorithms, and Reference Architecture (`IKISUGI`)

[English](PAPERS.md) | [日本語](PAPERS.ja.md) · [README](../README.md) | [日本語 README](../README.ja.md) · [Credits](../CREDITS.md)

This document maps the research papers, open-source inference engines, and algorithmic ideas implemented in **IKISUGI** (`strata-qsa27b` + WebUI), as well as the active research tracks under evaluation in [kuraneko1/IKISUGI#1](https://github.com/kuraneko1/IKISUGI/issues/1).

> **Scope note:** Sections 1–4 document papers and systems directly implemented in IKISUGI (`main`, `feat/fore-mtp-dfly2`, and `feat/262k-accuracy-speed`). Section 5 documents active research directions and roadmap candidates that are **under investigation / not yet implemented** in the engine.

---

## 1. Upstream Inference Engines & Kernel References (Implemented)

| System / Paper | Source | Role in IKISUGI |
| --- | --- | --- |
| **Strata (`Niko1221/Strata`)** | [Strata-Paper.pdf](paper/Strata-Paper.pdf) · [GitHub](https://github.com/Niko1221/Strata) | Upstream MIT base engine; Fork F4 Interleaved MMVQ (`native_mmvq_il`), `gigachat4` fusions (cross-layer `Add + RMSNorm`, `SwiGLU + Q8_1`), `hy4_spec` adaptive verify-length cost model + exponential backoff, `--serve` resident loop, and Python API/WebUI host ([`terminal/serve/server.py`](../terminal/serve/server.py)). |
| **ninfer-volta** | [drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta) | Volta (`sm_70`) V100 optimization design: async side-stream (`st_gdn`) overlapping GDN `commit_verify` behind next-round drafting, `__ldcs` GDN state streaming reads, pinned host embedding staging, CUDA Graph capture, and `HMMA.884` chunked GDN design principles. |
| **Basalt** | [jesdga95/basalt](https://github.com/jesdga95/basalt) | Qwen3.8-27B 16-token chunked Tensor-Core GDN prompt prefill (`gdn_prompt.hpp`) and Hy4-Flash DFly2 kernel structure. |
| **llama.cpp & Qwen3.8-27B-QSA-llama.cpp** | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) · [kuraneko1/Qwen3.8-27B-QSA-llama.cpp](https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp) | GGUF quantization formats (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `Q8_1`) and QSA v2 reference implementation for parity and speed comparisons. |
| **vLLM & SGLang (`Hy4-flash`)** | [vllm-project/vllm](https://github.com/vllm-project/vllm) · [sgl-project/sglang](https://github.com/sgl-project/sglang) | Production `dfly` / `DFLY` speculative decoding contracts: target sparse KV slot aliasing, zero extra drafter KV cache, anchor/fill-in block layout, and lossless verification semantics. |

---

## 2. Hybrid Recurrent–Sparse Attention Backbone & Long-Context Stability (Implemented)

| Paper / Source | Venue / Link | Key Mechanism & How IKISUGI Uses It |
| --- | --- | --- |
| **Gated Delta Networks: Improving Mamba2 with Delta Rule** | Yang et al., ICLR 2025 · [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Defines the Gated DeltaNet (GDN) linear recurrent rule and parallel chunked WY formulation. Implemented in [`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh) as a 16-token chunked Volta `HMMA.884` (`wmma::mma_sync`) 192-CTA prefill recurrence plus fused 4-tap causal Conv1D/SiLU/QK-L2Norm across the 48 GDN layers. |
| **On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability** | [arXiv:2608.30320](https://arxiv.org/pdf/2608.30320) · [HF: Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Target 64-layer 3:1 hybrid architecture (`48 GDN + 16 QSA`, `hidden=5120`, `24Q / 4KV`, `head_dim=256`, `rope_dim=64`, `attn_output_gate`, native `blk.64` MTP). |
| **Efficient Streaming Language Models with Attention Sinks (StreamingLLM)** | Xiao et al., ICLR 2024 · [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | Shows initial "sink" tokens stabilize attention softmax across long horizons. Basis for IKISUGI's QSA Indexer pinning (`--idx-pin-sink 4 --idx-pin-recent 32`) and `blk.64` MTP Sink+Window Ring (`--mtp-ring-sink 64 --mtp-ring-win 2048`). |
| **Native Sparse Attention (NSA)** & **QSA Indexer Suite** | Yuan et al., ACL 2025 · [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) · [qsa-indexer-forge](https://github.com/kuraneko1/qsa-indexer-forge) · [qsa-bench-240](https://github.com/kuraneko1/qsa-bench-240) | Hardware-aligned block sparse attention (`block=4`, Top-512 selected interior blocks + disjoint additive Sink 4 + Recent 32 = `Pin548`, with recency-first tie-breaking) and 16K–192K structured recall benchmarking. |
| **Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer** | [arXiv:2611.12127](https://arxiv.org/pdf/2611.12127) | Demonstrates how BF16 recurrent state rounding drift degrades long-horizon reasoning and inflates thinking length. Motivated keeping Full FP32 GDN state (`144 MiB` total = `3.00 MiB/layer`, context-length independent) in IKISUGI (`feat/262k-accuracy-speed` Phase 1). |
| **Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention** | [arXiv:2611.21917](https://arxiv.org/pdf/2611.21917) | Identifies that sparse block-selection failures concentrate in specific sensitive attention heads/layers. Combined with empirical swap-back ablations, motivated Phase 3 training-free selective teacher-GQA layer swap (`--teacher-gguf --gqa-layers top5\|top8\|top13`). |
| **StreamIndex: Memory-Bounded Compressed Sparse Attention via Streaming Top-k** | [arXiv:2605.02568](https://arxiv.org/abs/2605.02568) | Bounds sparse indexer memory via streaming/ring storage of past block keys, directly paralleling IKISUGI Milestone 14-5's `idx_k_pre` ring buffer (`-3.98 GiB` at `ctx=1M`). |
| **LongCat Recall Sparse Attention** | [arXiv:2611.27233](https://arxiv.org/pdf/2611.27233) | Co-designs key organization and block retrieval to preserve long-range recall under sparse top-k selection, complementing IKISUGI's `Pin548` and hybrid teacher-GQA recovery. |

---

## 3. Multi-Head Latent Attention (MLA), Post-Hoc Distillation & KV Quantization (Implemented)

| Paper / Source | Venue / Link | Key Mechanism & How IKISUGI Uses It |
| --- | --- | --- |
| **DeepSeek-V2** | DeepSeek-AI · [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | Introduces Multi-Head Latent Attention (MLA) with compressed latent KV (`c_kv`), decoupled rotary key (`k_rope`), and inference-time matrix absorption ($W_Q W_{UK}^T$, $W_{UV} W_O$). |
| **MLAfication: Efficiently Enabling High-Fidelity MLA for Modern LLMs** | [arXiv:2610.17202](https://arxiv.org/abs/2610.17202) · [JT-Ushio/MLAfication](https://github.com/JT-Ushio/MLAfication) | Solves the incompatibility between `QKNorm` and MLA matrix absorption via **Calibrated KNorm** and QKV-only PEFT distillation. Directly underpins IKISUGI's **Exact pre-quant FP32 KNorm** (`mla_k_inv_rms` applied cleanly inside absorbed MLA kernels). |
| **TransMLA: Multi-Head Latent Attention Is All You Need** | NeurIPS 2025 · [arXiv:2502.07864](https://arxiv.org/abs/2502.07864) | Establishes Balanced KV-PCA, partial-RoPE alignment, and algebraic equivalence proofs showing MLA strictly generalizes GQA under matched KV budgets. |
| **MHA2MLA** | ACL 2025 · [arXiv:2502.14837](https://arxiv.org/abs/2502.14837) | Pioneered post-hoc partial-RoPE removal and joint KV-SVD conversion from pretrained GQA/MHA models to MLA. |
| **X-EcoMLA: Upcycling Pre-Trained Attention into MLA** | [arXiv:2503.11132](https://arxiv.org/html/2503.11132v3) | Demonstrates **Dynamic Rank Selection** (allocating different latent ranks per layer according to singular-value sensitivity) beats uniform rank across layers. Implemented in IKISUGI (`main` commit `a266a4e`) as per-layer variable MLA ranks across `{256, 384, 512}` (e.g., avg rank `384.0`, max `512`). |
| **Attention Editing: A Versatile Framework for Cross-Architecture Attention Conversion** | [arXiv:2604.05688](https://arxiv.org/abs/2604.05688) | Formalizes two-stage progressive GQA→MLA distillation (layer-wise teacher forcing followed by end-to-end model-level KL distillation) used in companion MLA conversion pipelines. |
| **QuantMLA: Function-Aligned Dual-Path Quantization for Low-Bit MLA KV Caching** | [arXiv:2609.36760](https://arxiv.org/pdf/2609.36760) | Shows `c_kv` (content latent) tolerates aggressive `Q4_0`/`INT4` quantization while `k_rope` (positional RoPE key) requires higher precision (`Q8_0`/`FP16`). Implemented directly in IKISUGI (`Q4_0`/`Q8_0` `c_kv` + `Q8_0`/`FP16` `k_rope`, achieving **7.88 KiB/tok** at `Q4_0/Q8_0` and `1.97 GiB` total KV at `256K`). |
| **RAQ-MLA: Role-Aware Quantization for Multi-Head Latent Attention Caches** | [arXiv:2610.33625](https://arxiv.org/html/2610.33625v1) | Further formalizes role-aware precision allocation between `c_kv` and `k_rope`, supporting IKISUGI's decoupled `--mla-kv-q8` and `--mla-krope-q8` / `--mla-krope-fp16` controls. |
| **Vortex** | [alphaXiv:2606.06453](https://www.alphaxiv.org/abs/2606.06453) | Custom CUDA decode architecture pairing MLA, 8-bit KV, and two-stage sparse indexer/attention execution; informed IKISUGI's separated indexer-scoring and Split-K Shared-KV WMMA MLA decode kernels. |
| **KV-Kaizen** | [alphaXiv:2609.37988](https://www.alphaxiv.org/abs/2609.37988) | Compares Precision, Rank (MLA), and Depth (CLA) under matched 4× KV compression budgets, finding Rank + Precision outperforms pure cross-layer KV sharing (CLA). Guided keeping per-layer MLA ranks over aggressive CLA. |
| **GigaChat 4** & **Artem0906 Hybrid QSA-MLA** | [Tech Report](https://giga.chat/blog/en/posts/gigachat-4-tech-report) · [HF Model](https://huggingface.co/Artem0906/Qwen3.8-Flash-Next-hybrid-attention) | GigaChat 4 provides an industrial 3:1 GDN+MLA/DSA architecture reference (`kv_lora_rank=512, rope_dim=64`); Artem0906 validated layer-local distillation + tail fine-tuning on Qwen3.8 QSA→MLA at 512K. |

---

## 4. Speculative Decoding — MTP, DFly2, Tree Verification & Lossless Sampling (Implemented)

| Paper / Source | Venue / Link | Key Mechanism & How IKISUGI Uses It |
| --- | --- | --- |
| **Fast Inference from Transformers via Speculative Decoding** | Leviathan et al., ICML 2023 · [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | Foundational draft-then-verify algorithm and lossless rejection sampling proving exact target output distribution preservation. |
| **Accelerating Large Language Model Decoding with Speculative Sampling** | Chen et al., 2023 · [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) | Establishes standard speculative sampling acceptance/residual resampling rules used in IKISUGI's lossless GPU sampler (`engine/src/kernels/cuda/sampler.cu`). |
| **DeepSeek-V3 Technical Report (Multi-Token Prediction)** | DeepSeek-AI · [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | Basis for native Single-Layer MTP (`blk.64`, `--mtp` / `--mtp-k 1..5`) with zero external drafter files (`+330 MB` weights) and exact `mtp_kv_only` prefill synchronization. |
| **DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity** | Tencent · [arXiv:2611.34776](https://arxiv.org/abs/2611.34776) | Core block-parallel drafter implemented in [`dfly2_drafter.cuh`](../engine/src/qsa27b/dfly2_drafter.cuh): **KV Share** (targets layers 51/55/59), **Index Share**, **Gated Anchor Fusion** (`eh_proj`), and **Intra-block Sequential Hidden Correction** (`hidden_corr`), achieving **zero private drafter KV cache** and zero drafter prefill. |
| **AngelSpec** & **Hunyuan Hy4-Flash** | [arXiv:2607.25852](https://arxiv.org/pdf/2607.25852) · [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec) · [Hy4-flash](https://github.com/Tencent-Hunyuan/Hy4-flash) | Training/inference ecosystem for DFly2 block-parallel drafting and LK-DPACE online distillation, paired with Strata's `hy4_spec` adaptive cost-model verify controller + exponential backoff. |
| **Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement (RSD)** | Jeon et al., 2024 · [arXiv:2402.14160](https://arxiv.org/abs/2402.14160) | Exact mathematical foundation for IKISUGI Phase 2's **`RRSw2`** (Sequential Rejection Sampling without replacement for 2-branch FoRE `2a`/`2a-mtp` sampled verification), guaranteeing unbiased target distribution matching (verified to `tv_ana <= 1.57e-08 < 1e-6` in `--rrsw-self-test`). |
| **Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding** | Chen et al., NeurIPS 2024 · [arXiv:2402.12374](https://arxiv.org/abs/2402.12374) | Tree-structured verification and hardware-aware optimal tree depth/width trade-offs informing FoRE 2-branch tree design and cost-model gating. |
| **SpecTr: Fast Speculative Decoding via Optimal Transport** | Sun et al., ICLR 2024 · [arXiv:2310.15141](https://arxiv.org/abs/2310.15141) | Multi-candidate sequential selection verification theory complementing `RRSw2` multi-branch verification. |
| **MagicDec** & **LongSpec** | [arXiv:2408.11049](https://arxiv.org/abs/2408.11049) · [arXiv:2502.17421](https://arxiv.org/abs/2502.17421) | Show that drafter KV caches must stay memory-bounded at long context using sink + sliding-window caches so speculative overhead does not regress below plain decode. Directly motivated IKISUGI Phase 1's `blk.64` **MTP Sink+Window Ring** (`S=64, W=2048` → `11.88 ms → 0.72–0.77 ms` at 256K). |
| **Draft Less, Retrieve More: Hybrid Tree Construction for Speculative Decoding (Graft)** | [arXiv:2605.20104](https://arxiv.org/pdf/2605.20104) | Hybrid tree construction combining stronger root predictions with fast parallel continuations—directly mirrored by IKISUGI's **FoRE (`1b` / `2a` / `2a-mtp`)** combining `blk.64` MTP-1 for high-accuracy root/fork tokens with DFly2 parallel fill-in slots. |

---

## 5. Active Research Directions & Roadmap (Under Investigation)

> **Status:** The papers below are **not yet implemented** in IKISUGI. They are tracked for upcoming ablation gates in [kuraneko1/IKISUGI#1](https://github.com/kuraneko1/IKISUGI/issues/1) and documented in detail on `feat/262k-accuracy-speed` under `docs/research/2026-12-02-deep-research-comprehensive/`.

### 5.1 Zero-KV-Increase Accuracy, Rotation Quantization & Long-Context Extrapolation

| Paper / Source | Link | Research Objective for IKISUGI |
| --- | --- | --- |
| **RoLaQ: Joint Rotation and Range Calibration for 2-Bit KV Caches in MLA** | [arXiv:2610.20686](https://arxiv.org/abs/2610.20686) | Fold orthogonal rotation matrices offline into `w_dkv` / `w_uk` / `w_uv` (zero inference overhead) to suppress outliers before low-bit `c_kv` quantization (`IQ4_NL` / 2–4 bit). |
| **FlagRot: Selective Rotation for Low-Bit KV Caches** | [arXiv:2611.03992](https://arxiv.org/pdf/2611.03992) | Selective per-head/channel rotation targeting outlier channels in MLA/GQA caches. |
| **STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization** | [arXiv:2609.38169](https://arxiv.org/pdf/2609.38169) | Layer/time-step sensitivity analysis for GDN recurrent state precision vs FP32 vs stochastic rounding. |
| **KVPath: Connecting Key-Value Representations Across Transformer Layers** | [arXiv:2611.16072](https://arxiv.org/html/2611.16072v1) | Cross-layer residual delta latent sharing ($\Delta c_{KV}$) as a higher-fidelity alternative to naive CLA. |
| **Opal: On-Policy Attention Linearization** | [arXiv:2609.31947](https://arxiv.org/html/2609.31947v1) | On-policy self-distillation on student rollouts to eliminate recurrent state drift (`S_t`) in GDN+Attention hybrids. |
| **KV-Lingo: Learning KV-Cache Translators with Distillation** | [arXiv:2609.32610](https://arxiv.org/html/2609.32610v1) | Next-token KL distillation over pure elementwise cache MSE for frozen-model cache translators. |
| **TreeWY: Speculative Verification for Gated DeltaNet Hybrids** | [arXiv:2608.20961](https://arxiv.org/pdf/2608.20961) | Chunked WY tree-structured GDN verification to accelerate multi-branch tree verification (`T > 6`). |
| **YaRN: Efficient Context Window Extension of Large Language Models** | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) | Synchronizing static YaRN (`s=4`, `ctx > 256K`) across all 13 RoPE sites plus DFly2, MTP, and QSA Indexer for >256K up to 1M RULER/NIAH. |

### 5.2 Looped Transformers × MLA on Single V100

| Paper / Repo | Link | Research Objective for IKISUGI |
| --- | --- | --- |
| **TALA: Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents** | [arXiv:2611.39694](https://arxiv.org/abs/2611.39694) | Decomposes attention KV into a cross-layer shared **Base** latent + small per-layer **Stage** latent with 2-term matrix absorption; outperforms wide independent MLA even in non-looped ($R=1$) NIAH (`+14.76 pt`) and supports `TALA+SWA`. |
| **`Looped-Qwen3.8-27B` (`jasontitus/loopedqwen`) & `LoopCD-Hidden`** | [GitHub](https://github.com/jasontitus/loopedqwen) · [HF Adapter](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) · [arXiv:2610.02185](https://arxiv.org/abs/2610.02185) | 3-zone `Qwen3.8-27B` looping (`prelude L0..23` 1×, `core L24..39` × $T$, `coda L40..63` 1×) + `LoopCD-Hidden` extrapolation before `coda`. Keeps DFly2 paired layers (`L51/55/59`) outside the loop and keeps `core` QSA KV compact under MLA. |
| **LoopRes: Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals** | [arXiv:2611.31094](https://arxiv.org/abs/2611.31094) | Attention Residuals + loop-index keys + bounded residual window ($W=2..3$) showing partial-core looping outperforms all-layer looping at matched FLOPs. |
| **Looped Latent Attention (LLA)** | [arXiv:2607.15456](https://arxiv.org/html/2607.15456v2) | Cross-loop KV compression via SVD + distilled codec along the low-rank loop axis. |
| **Scaling Looped MoE Language Models** | [arXiv:2611.34276](https://arxiv.org/abs/2611.34276) | Gated workspace fusion and prelude→coda residual connectivity for MLA/KDA backbones. |
| **MoLT / U-MoLT (Mixture-of-Loops Transformer)** | [hustvl/MoLT](https://github.com/hustvl/MoLT) | `MoLA` cross-loop memory attention achieving 1× latency and 1× persistent KV cache on hybrid GDN+Attention models via continual pretraining. |
| **Floodgates: Looped Models are Fast Multi-Token Predictors** | [arXiv:2611.33896](https://arxiv.org/abs/2611.33896) | Drafter-free shallow-loop + masked parallel block self-speculation compatible with single shared KV cache. |
| **CDB: Depth-adaptive Inference via Continuous Depth Batching** | [arXiv:2608.09444](https://arxiv.org/abs/2608.09444) | Token-level early-exit batch scheduling bounds and constraints on non-looped prelude/coda overhead ($F_0$). |

---

## 6. Component-to-Paper Mapping (`strata-qsa27b`)

| IKISUGI Kernel / Flag / Subsystem | Primary Literature & Engineering Origin | Notes |
| --- | --- | --- |
| `k_gdn_wy_recur` / `k_gdn_seq` (FP32 state, 192-CTA WMMA WY) | [GDN (`2412.06464`)](https://arxiv.org/abs/2412.06464), [Basalt](https://github.com/jesdga95/basalt), [ninfer-volta](https://github.com/drcain1/ninfer-volta), [Lost in Rounding (`2611.12127`)](https://arxiv.org/pdf/2611.12127) | Full FP32 recurrent state (`144 MiB`); async `st_gdn` overlap (`0` spills). |
| `k_qsa_mla_*` + `mla_k_inv_rms` + Variable Ranks | [DeepSeek-V2 (`2405.04434`)](https://arxiv.org/abs/2405.04434), [MLAfication (`2610.17202`)](https://arxiv.org/abs/2610.17202), [X-EcoMLA (`2503.11132`)](https://arxiv.org/html/2503.11132v3), [Vortex (`2606.06453`)](https://www.alphaxiv.org/abs/2606.06453) | Exact pre-quant FP32 KNorm + `{256, 384, 512}` Volta WMMA kernels. |
| `--mla-krope-q8` / `Q4_0` `c_kv` | [QuantMLA (`2609.36760`)](https://arxiv.org/pdf/2609.36760), [RAQ-MLA (`2610.33625`)](https://arxiv.org/html/2610.33625v1) | `7.88 KiB/tok` total MLA KV (`1.97 GiB` @ `256K`, fits `1M` on single 32GB V100). |
| `--idx-pin-sink 4 --idx-pin-recent 32` + `idx_k_pre` Ring | [StreamingLLM (`2309.17453`)](https://arxiv.org/abs/2309.17453), [NSA (`2502.11089`)](https://arxiv.org/abs/2502.11089), [StreamIndex (`2605.02568`)](https://arxiv.org/abs/2605.02568) | `Pin548` stops 128K token-stutter; `idx_k_pre` ring saves `-3.98 GiB` @ `1M`. |
| `--mtp-ring-sink 64 --mtp-ring-win 2048` | [DeepSeek-V3 (`2412.19437`)](https://arxiv.org/abs/2412.19437), [MagicDec (`2408.11049`)](https://arxiv.org/abs/2408.11049), [LongSpec (`2502.17421`)](https://arxiv.org/abs/2502.17421) | Cuts `mtp1` @ `256K` from `11.88 ms` to `0.72–0.77 ms`, saves `+420 MiB` VRAM @ `256K`. |
| `--dfly2` / `--dfly2-q8` / `--draft-vocab-file` | [DFly2 (`2611.34776`)](https://arxiv.org/abs/2611.34776), [AngelSpec (`2607.25852`)](https://arxiv.org/pdf/2607.25852), [Strata](https://github.com/Niko1221/Strata) | KV Share + Index Share on layers 51/55/59 + `hy4_spec` adaptive verify controller. |
| `--fore-mode 1b\|2a\|2a-mtp` + `RRSw2` | [Graft (`2605.20104`)](https://arxiv.org/pdf/2605.20104), [RSD (`2402.14160`)](https://arxiv.org/abs/2402.14160), [Sequoia (`2402.12374`)](https://arxiv.org/abs/2402.12374), [SpecTr (`2310.15141`)](https://arxiv.org/abs/2310.15141) | `blk.64` MTP-1 root/fork + DFly2 parallel slots + unbiased `RRSw2` sampled tree verification. |
| `--teacher-gguf --gqa-layers top5\|top8\|top13` | [Lost in a Few Heads (`2611.21917`)](https://arxiv.org/pdf/2611.21917), [LongCat (`2611.27233`)](https://arxiv.org/pdf/2611.27233) | Training-free selective swap of top sensitive QSA layers to `Q8_0` teacher GQA. |

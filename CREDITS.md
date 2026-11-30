# Credits & Attributions (`strata-qsa27b` / Qwen3.8-27B QSA v2 + DFly2)

This branch (`feat/qsa-dfly2`) builds on **Strata** and draws architectural ideas, kernel optimization patterns, and algorithmic designs from the following open-source inference engines, training frameworks, and research papers. All credit for the original techniques belongs to their respective authors and communities.

## Inference Engines & CUDA Kernel References

- **Strata (`Niko1221/Strata`)** — MIT License
  - URL: https://github.com/Niko1221/Strata
  - Referenced components:
    - Core Strata engine, Fork F4 Interleaved MMVQ (`native_quantize_q8_1_il`, `native_mmvq_il`), `gigachat4` (Phases 39–56b: cross-layer `Add+RMSNorm` fusion, fused SwiGLU+Q8_1, 4-way GDN projection fusion, `sm_70` wide coalesced dequant, Direct PTX `HMMA.884` prefill attention), and `inkling2` decode paths.
    - Native Hy4-Flash + DFly2 implementation (`engine/src/hy4flash/run/hy4_dfly2.hip.h`, `hy4_spec.hip.h`, `hy4_graph.hip.h`): in-place target KV-slot aliasing for draft blocks, positional zero-restore KV rollback, cost-model adaptive verify-length controller (`argmax_k (1 + E_k) / t_verify(k+1)`), and outer plain-decode exponential back-off.
- **ninfer-volta (`drcain1/ninfer-volta`)**
  - URL: https://github.com/drcain1/ninfer-volta
  - Referenced components:
    - Volta (`sm_70`) V100 optimization techniques for Qwen3.8-27B GDN: BF16 linear GDN state with FP32 internal recurrence, async side-stream (`st_gdn`) overlapping GDN `commit_verify` behind next-round drafting, `__ldcs` streaming reads on GDN state, pinned host embedding staging, single CUDA Graph capture for decode/verify, and Volta `HMMA.884` chunked GDN/attention design principles.
- **Basalt (`jesdga95/basalt`)** — MIT License
  - URL: https://github.com/jesdga95/basalt
  - Referenced components:
    - Native Hy4-Flash + DFly2 implementation (`src/models/hy4flash/dfly.hpp`, `include/basalt/models/hy4flash/dfly_kernels.hpp`) and Qwen3.8-27B 16-token chunked Tensor-Core GDN prompt prefill (`include/basalt/kernels/gdn_prompt.hpp`, `src/kernels/cuda/gdn_prompt.cu`).
- **vLLM (`vllm-project/vllm`)** — Apache-2.0 License
  - URL: https://github.com/vllm-project/vllm (`vllm/vllm-openai:hy4-flash`, https://recipes.vllm.ai/tencent/Hy4)
  - Referenced components:
    - Production `dfly` speculative decoding architecture (target sparse KV aliasing, zero extra drafter KV cache, anchor/fill-in block layout, lossless greedy & rejection sampling verification).
- **SGLang (`sgl-project/sglang`)** — Apache-2.0 License
  - URL: https://github.com/sgl-project/sglang (`lmsysorg/sglang:hy4-flash`)
  - Referenced components:
    - Production `DFLY` speculative decoding serving, megakernel verify-shard / gathered sampler / draft attention seams.
- **llama.cpp (`ggml-org/llama.cpp`)** — MIT License
  - URL: https://github.com/ggml-org/llama.cpp
  - Referenced components:
    - GGUF quantization formats (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_1`) and QSA v2 baseline parity/speed benchmarking reference.

## Models, Speculative Decoding Algorithms & Training Frameworks

- **Tencent DFly2 & AngelSpec (`Tencent/AngelSpec`)** — Apache-2.0 License
  - Paper: *DFly2: Turbocharging Long-Context Speculative Decoding* — https://arxiv.org/html/2611.34776v1
  - Repository: https://github.com/Tencent/AngelSpec
  - Referenced components:
    - Block-parallel DFly2 drafter architecture: KV Share, Index Share, Gated Anchor Fusion (`eh_proj`), Intra-block Sequential Hidden Correction (`hidden_corr`), and LK-DPACE / online distillation training methodology.
- **Tencent Hunyuan Hy4-Flash (`Tencent-Hunyuan/Hy4-flash`) & Hy4 (`Tencent-Hunyuan/Hy4`)**
  - Repositories: https://github.com/Tencent-Hunyuan/Hy4-flash , https://github.com/Tencent-Hunyuan/Hy4
  - Referenced components:
    - Flagship production deployment of DFly2 on sparse attention (`IndexPool` / `IndexCache`), megakernel + 4-bit quantization + DFly2 co-design.
- **DSpark**
  - Referenced components:
    - Confidence-scheduled dynamic drafting threshold (`--draft-thresh`) for skipping low-confidence speculative slots.
- **flash-linear-attention (`fla-org/flash-linear-attention`)** — MIT License
  - URL: https://github.com/fla-org/flash-linear-attention
  - Referenced components:
    - Triton `chunk_gated_delta_rule` used in the online DFly2 distillation pipeline.

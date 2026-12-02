# Credits & Attributions (`IKISUGI` / `strata-qsa27b`)

[README](README.md) | [日本語 README](README.ja.md) · [Papers & Algorithms](docs/PAPERS.md) | [論文・アルゴリズム解説](docs/PAPERS.ja.md)

**IKISUGI** builds on **Strata** and draws architectural ideas, CUDA kernel optimization patterns, and algorithmic designs from the following open-source inference engines, training frameworks, and research papers. All credit for the original techniques belongs to their respective authors and communities. For full literature mappings and arXiv references, see [`docs/PAPERS.md`](docs/PAPERS.md) ([日本語](docs/PAPERS.ja.md)).

---

## Inference Engines & CUDA Kernel References

- **Strata (`Niko1221/Strata`)** — MIT License
  - URL: https://github.com/Niko1221/Strata (also [`docs/paper/Strata-Paper.pdf`](docs/paper/Strata-Paper.pdf))
  - Referenced components:
    - Core Strata engine, Fork F4 Interleaved MMVQ (`native_quantize_q8_1_il`, `native_mmvq_il`), `gigachat4` (cross-layer `Add+RMSNorm` fusion, fused `SwiGLU+Q8_1`, 4-way GDN projection fusion, `sm_70` wide coalesced dequant, Direct PTX `HMMA.884` prefill attention), `inkling2` decode paths, and the resident Python API/WebUI server (`terminal/serve/server.py`).
    - Native Hy4-Flash + DFly2 implementation (`hy4_dfly2.hip.h`, `hy4_spec.hip.h`, `hy4_graph.hip.h`): in-place target KV-slot aliasing for draft blocks, positional zero-restore KV rollback, cost-model adaptive verify-length controller (`argmax_k (1 + E_k) / t_verify(k+1)`), and outer plain-decode exponential back-off.
- **ninfer-volta (`drcain1/ninfer-volta`)**
  - URL: https://github.com/drcain1/ninfer-volta
  - Referenced components:
    - Volta (`sm_70`) V100 optimization techniques for Qwen3.8-27B GDN: BF16 linear GDN state with FP32 internal recurrence, async side-stream (`st_gdn`) overlapping GDN `commit_verify` behind next-round drafting, `__ldcs` streaming reads on GDN state, pinned host embedding staging, single CUDA Graph capture for decode/verify, and Volta `HMMA.884` chunked GDN/attention design principles.
- **Basalt (`jesdga95/basalt`)** — MIT License
  - URL: https://github.com/jesdga95/basalt
  - Referenced components:
    - Native Hy4-Flash + DFly2 implementation (`src/models/hy4flash/dfly.hpp`, `include/basalt/models/hy4flash/dfly_kernels.hpp`) and Qwen3.8-27B 16-token chunked Tensor-Core GDN prompt prefill (`include/basalt/kernels/gdn_prompt.hpp`, `src/kernels/cuda/gdn_prompt.cu`).
- **vLLM (`vllm-project/vllm`)** — Apache-2.0 License
  - URL: https://github.com/vllm-project/vllm (https://recipes.vllm.ai/tencent/Hy4)
  - Referenced components:
    - Production `dfly` speculative decoding architecture (target sparse KV aliasing, zero extra drafter KV cache, anchor/fill-in block layout, lossless greedy & rejection sampling verification).
- **SGLang (`sgl-project/sglang`)** — Apache-2.0 License
  - URL: https://github.com/sgl-project/sglang
  - Referenced components:
    - Production `DFLY` speculative decoding serving, megakernel verify-shard / gathered sampler / draft attention seams.
- **llama.cpp (`ggml-org/llama.cpp`)** — MIT License & **Qwen3.8-27B-QSA-llama.cpp**
  - URLs: https://github.com/ggml-org/llama.cpp · https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp
  - Referenced components:
    - GGUF quantization formats (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `Q8_1`) and QSA v2 reference implementation for parity and speed benchmarking.
- **Vortex**
  - Paper: https://www.alphaxiv.org/abs/2606.06453
  - Referenced components:
    - Two-stage sparse indexer/attention CUDA decode architecture with MLA + 8-bit KV caching.

---

## Models, Attention Compression & Long-Context Stability

- **Qwen3.8-27B (`Qwen/Qwen3.8-27B`)** & **Qwen3.8-Next Architecture**
  - URLs: https://huggingface.co/Qwen/Qwen3.8-27B · https://arxiv.org/pdf/2608.30320
  - Referenced components: Base 64-layer 3:1 GDN + Attention hybrid architecture and native `blk.64` MTP layer.
- **Gated Delta Networks & `flash-linear-attention` (`fla-org/flash-linear-attention`)** — MIT License
  - URLs: https://arxiv.org/abs/2412.06464 · https://github.com/fla-org/flash-linear-attention
  - Referenced components: GDN delta rule and parallel chunked WY formulation.
- **DeepSeek-V2 & DeepSeek-V3**
  - URLs: https://arxiv.org/abs/2405.04434 · https://arxiv.org/abs/2412.19437
  - Referenced components: Multi-Head Latent Attention (MLA) with matrix absorption and single-layer Multi-Token Prediction (MTP).
- **MLAfication, TransMLA, MHA2MLA, X-EcoMLA, Attention Editing**
  - URLs: https://arxiv.org/abs/2610.17202 · https://arxiv.org/abs/2502.07864 · https://arxiv.org/abs/2502.14837 · https://arxiv.org/html/2503.11132v3 · https://arxiv.org/abs/2604.05688
  - Referenced components: Calibrated/Exact KNorm compatibility under MLA matrix absorption, Balanced KV-PCA, Dynamic per-layer rank selection (`{256, 384, 512}`), and two-stage distillation.
- **QuantMLA & RAQ-MLA**
  - URLs: https://arxiv.org/pdf/2609.36760 · https://arxiv.org/html/2610.33625v1
  - Referenced components: Decoupled role-aware quantization of `c_kv` (`Q4_0`/`Q8_0`) and `k_rope` (`Q8_0`/`FP16`).
- **StreamingLLM, Native Sparse Attention (NSA), StreamIndex, Lost in Rounding, Lost in a Few Heads**
  - URLs: https://arxiv.org/abs/2309.17453 · https://arxiv.org/abs/2502.11089 · https://arxiv.org/abs/2605.02568 · https://arxiv.org/pdf/2611.12127 · https://arxiv.org/pdf/2611.21917
  - Referenced components: Additive Sink+Recent indexer pinning (`Pin548`), `idx_k_pre` ring buffer, Full FP32 recurrent GDN state for long-horizon stability, and selective teacher-GQA layer replacement.

---

## Speculative Decoding Algorithms & Training Frameworks

- **Tencent DFly2 & AngelSpec (`Tencent/AngelSpec`)** — Apache-2.0 License
  - Paper: *DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity* — https://arxiv.org/abs/2611.34776
  - Repository: https://github.com/Tencent/AngelSpec
  - Referenced components: Block-parallel DFly2 drafter architecture (KV Share, Index Share, Gated Anchor Fusion `eh_proj`, Intra-block Sequential Hidden Correction `hidden_corr`) and LK-DPACE online distillation methodology.
- **Tencent Hunyuan Hy4-Flash (`Tencent-Hunyuan/Hy4-flash`) & Hy4 (`Tencent-Hunyuan/Hy4`)**
  - Repositories: https://github.com/Tencent-Hunyuan/Hy4-flash , https://github.com/Tencent-Hunyuan/Hy4
  - Referenced components: Flagship production deployment of DFly2 on sparse attention (`IndexPool` / `IndexCache`), megakernel + 4-bit quantization + DFly2 co-design.
- **Speculative Decoding, Recursive Speculative Decoding (RSD), Sequoia, SpecTr, MagicDec, LongSpec, Graft**
  - URLs: https://arxiv.org/abs/2211.17192 · https://arxiv.org/abs/2302.01318 · https://arxiv.org/abs/2402.14160 · https://arxiv.org/abs/2402.12374 · https://arxiv.org/abs/2310.15141 · https://arxiv.org/abs/2408.11049 · https://arxiv.org/abs/2502.17421 · https://arxiv.org/pdf/2605.20104
  - Referenced components: Lossless GPU rejection sampling, without-replacement 2-branch sampled tree verification (`RRSw2` via RSD), bounded `blk.64` Sink+Window ring (`S=64, W=2048`), and hybrid MTP+DFly2 FoRE tree construction.
- **DSpark**
  - Referenced components: Confidence-scheduled dynamic drafting threshold (`--draft-thresh`) for skipping low-confidence speculative slots.

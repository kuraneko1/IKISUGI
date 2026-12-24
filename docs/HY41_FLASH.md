# Hy4.1-flash (hy4flash family)

Status: **scaffold only, not runnable.** This page records the porting plan and the
registration point (`engine/src/hy4flash/hy4flash_arch.hpp`). There is no
`strata-hy4flash` binary yet, no loader, and no measured speed. Nothing on this
page is a support claim.

## The model

Tencent Hy4.1-flash: 220B parameters total, about 12B active per token,
1,048,576-token context, text and image input. The skeleton is the same as
Hy4-flash: 42 layers, LatentMoE with 512 routed experts (top-16 plus one shared
expert), a 63.5B Engram n-gram lookup table, a vision tower, and a DFly2.1
speculative-decoding drafter. The GGUF architecture string is `hy_v4_flash`.

Because the skeleton matches Hy4-flash, the upstream Strata Hy4-Flash engine
(`strata-hy4`, added in upstream release 0.2.18, measured upstream on
2x Tesla V100 32GB) is the kernel source for this port. The kernels take shape
constants from checkpoint metadata, so they carry over; what changes is the
weight pack, the DFly2.1 drafter weights, and the tokenizer data.

## Family rules for this port

Following [MODEL_ADDITION.md](MODEL_ADDITION.md):

- One family = `engine/src/hy4flash/` + one dedicated binary
  (`strata-hy4flash`, not yet created). No architecture branches inside other
  families' engine paths.
- No model discrimination inside kernels. Discrimination lives only in the
  loader (architecture verification, `hy4flash_arch.hpp`) and at launch
  (family choice).
- The loader verifies `general.architecture == "hy_v4_flash"` and fails loudly
  on mismatch. Model identity never comes from a file name.
- Volta sm_70 needs CUDA 12.x (sm_70 was dropped in CUDA 13). No FP8/FP4
  tensor-core or other arch-specific intrinsic without a fallback or a
  build-time gate.

## Weight sources (not yet converted)

| Source | Size | Notes |
| --- | --- | --- |
| Xylolabs/Hy4.1-flash-GGUF Q4_K_M | 97.8 GB trunk + 35.6 GB Engram | KL 0.0195 vs BF16, top-1 agreement 97.1% (publisher-measured). Engram shard is read row-wise from SSD. |
| AngelSlim/Hy4.1-flash-GGUF | Q4_K_M 105.0 GB + 63.4 GB Engram | Tencent's AngelSlim team; Engram shard is heavier. |
| tencent/Hy4.1-flash-INT4 | about 215 GB | Official INT4 (W4A8). vLLM/SGLang serve it on Ampere and newer; not a Volta path. |
| tencent/Hy4.1-flash (BF16) | about 441 GB | Conversion source of truth. |

The conversion table (source dtype -> stored dtype per tensor class) will be
published here when the converter exists. Until then no conversion is claimed.
llama.cpp reads the GGUF builds from release b13681 onward; that is a
reference path for output comparison, not this engine.

## Placement sketch for 2x V100 32GB + 64GB RAM

Unmeasured planning arithmetic only:

- Trunk (Q4_K_M, 97.8 GB) splits across VRAM (64 GB) and pinned host RAM.
- Engram table (35.6 GB, Xylolabs shard) stays on SSD and is read row-wise;
  only a few rows are touched per token.
- KV cache and workspace come out of the same VRAM budget; context length is
  the knob that trades against resident experts.

## Remaining work

1. Import the upstream `strata-hy4` kernels into `engine/src/hy4flash/`,
   gated for sm_70 with fallbacks where upstream assumes newer archs.
2. GGUF loader with architecture verification and metadata-driven shapes.
3. Converter or pack reader for the chosen weight source, with the conversion
   table published above.
4. DFly2.1 drafter wiring (flag-gated; the standard path stays exact).
5. Vision tower wiring.
6. Greedy baseline recording, then benchmarks per
   [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md): prefill and decode
   separately, matched conditions, expert hit rate stated.
7. Launcher family registration (`strata launch --family hy4flash`) once the
   binary exists. Until then the family is not selectable anywhere.

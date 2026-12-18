# Mistral 5 (NemoChonk) support

Status: **implemented** as a standalone Linux/CUDA V100 engine (`strata-mistral5`), merged in PR #15.
Prefill/decode optimization rounds are merged into `main` (integ11). The engine is not yet wired into
`strata launch`, the desktop app, or the Terminal model list.

## Models

- Nano: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview (95B / 7B active)
- Flash: https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview (422B / 24B active)

Reference implementation: https://github.com/antirez/ds4/pull/1421

Architecture supported by the engine:

- Wide Residual (3 streams)
- Hybrid Gated DeltaProduct + NoPE MQA with DSA top-2048 sparse indexer
- Latent Shortcut MoE: 512 routed experts, pre-packed MXFP4 experts, FP16 dense weights
- MTP head (depth 1-3), Pixtral vision, Tekken tokenizer
- V100 (sm_70) FP16 Tensor Core prefill, fused MXFP4 WMMA grouped MoE, prompt-adaptive
  prefill slabs (1K/4K/8K), phase-split VRAM elasticity, prefix-cache reuse
- 2-GPU layer-split pipeline (`--gpus` / `--gpu2` / `--split-block`)
- CUDA Graphs, pinned host RAM expert tier + AVX2 CPU MoE

Host memory:
- `tok_embeddings.weight` is read directly from the read-only safetensors or GGUF file mapping
  for the life of the engine, instead of being copied into a 1.5 GiB host buffer. If the mapped
  range is unaligned or cannot be mapped, the engine falls back to the host copy.

Vision memory:
- The Pixtral image encoder uses a lifetime-aliased temporary GPU workspace that is cached and
  reused across images (variable capacity; one allocation instead of per-image buffers). It is
  released on vision eviction, after the `--vision-evict-sec` idle timeout, or on teardown.
- `--vision-ondemand` keeps the ~3.08 GiB encoder weights in pinned host RAM and loads them into
  GPU 0 on the first image. When VRAM is full it streams weights from pinned RAM and backs off
  the slab-allocation retry (2 s up to 60 s) instead of retrying on every image.

## Build

Requires Linux, one or two NVIDIA Tesla V100 (sm_70), a CUDA 12.x toolkit (sm_70 was dropped
in CUDA 13), and a host compiler supported by that toolkit.

```sh
cmake -S engine -B engine/build-mistral5 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=OFF
cmake --build engine/build-mistral5 --target strata-mistral5 -j"$(nproc)"
```

## Convert to GGUF

Dense 2D matrices are stored as FP16, 1D vectors as F32, and routed MXFP4 experts are
pre-packed as 17-byte/32-element blobs (`[scale | 16 bytes]`). `params.json` and
`tekken.json` are embedded in the GGUF metadata.

```sh
python3 tools/convert_mistral5_to_gguf.py \
  --model-dir /path/to/NemoChonk-MXFP4 \
  --out /path/to/NemoChonk-FP16-MXFP4.gguf \
  --threads 4
```

## Run

```sh
# One-shot generation
./engine/build-mistral5/strata-mistral5 --model-dir /path/to/NemoChonk.gguf \
  --prompt "The capital of France is"

# 2-GPU layer-split (V100 x2)
./engine/build-mistral5/strata-mistral5 --model-dir /path/to/NemoChonk.gguf \
  --gpus 0,1 --split-block -1

# OpenAI-compatible server + WebUI
./engine/build-mistral5/strata-mistral5 --model-dir /path/to/NemoChonk.gguf \
  --serve 8000 --host 127.0.0.1 --webui-dir terminal/serve/web
```

TP=2 (`--tp 2 --gpus 0,1`) requires a native GGUF with OCP-interleaved MXFP4 experts and
always uses the Q8_0 KV cache (`--kv-q8` is implied). `--split-half` and FP16 KV are not
supported with `--tp 2`. All MXFP4 experts are sharded 50:50 and stay 100% VRAM-resident on both
GPUs, so `--vram-cache-gb` is rejected and `--vram-headroom-gb` is ignored with `--tp 2`.
With `--tp 2` the verbose Memory plan and `Mistral5Stats` report the per-GPU dense+workspace,
KV+DSA+GDP state and expert-cache bytes.

## Opt-in A/B controls

These controls select alternative behavior for measurement. Unless noted, they are opt-in;
defaults keep the existing path.

- **MoE W2 fused weighted scatter epilogue** (`STRATA_MOE_FUSED_W2=0`): default on. The W2
  grouped MXFP4 GEMMs multiply each pair's output by its router weight and add it straight
  into `d_routed_lat` with `atomicAdd`, removing the `d_moe_y_f32` staging buffer and the
  separate `moe_scatter_accum_kernel`. `=0` restores the legacy staging buffer and scatter
  for A/B. On 2x V100 (V100-PCIE-32GB + PG500-216), prompt_9k (9,801 tokens, max-tokens 64):
  prefill 2,512.4 -> 2,490.2 ms (3,901 -> 3,936 tok/s), greedy output byte-identical to
  `baseline_9k.out`. On prompt_real_9k, warm median of 3 runs: 2,691.1 -> 2,678.3 ms,
  3 of 4 runs byte-identical to `baseline_phase1_9k.out` (the remaining run differs in the
  last token from the existing atomic-order nondeterminism). Free VRAM after expert cache
  increases by 54 MiB per GPU on the 2-GPU layer-split path (LMHead free 496 -> 550 MiB;
  Stage0/Stage1 Workspace 0.67/0.69 -> 0.62/0.64 GiB). The 1-GPU prefill slab also drops
  its 60/120/240 MiB `moe_y_f32` reservation at T=2048/4096/8192 (static).
- **2-GPU MQA mixer overlap with routed MoE** (`STRATA_MOE_MIXER_OVERLAP=0` disables all
  mixer/routed-MoE overlap and restores the pre-#95 aliased layout): default on. On the 2-GPU
  layer-split path, `d_dsa_scores` and `d_q` are allocated separately from `d_moe_h_f16` so the
  MQA mixer and shared expert run on the aux stream while routed-expert grouped GEMMs run on the
  main stream. A load-time VRAM gate falls back to the aliased layout (MQA overlap off) when a
  stage would not keep 100% of its experts plus the draft LMHead reserve. On 2x V100, prompt_9k
  (9,801 tokens, max-tokens 64, 1M ctx), interleaved A/B: prefill median 1,966 -> 1,904 ms
  (4,985 -> 5,147 tok/s), greedy output byte-identical to `baseline_9k.out`; decode with MTP off
  445.0 vs 444.9 ms (identical) and with MTP on unchanged within run-to-run accept noise.
  1M ctx free VRAM after expert cache 0.66/0.54 -> 0.59/0.47 GiB, LMHead MXFP4 free
  550 -> 486 MiB, LMSplit 0.50 -> 0.43 GiB, 100% experts kept on both stages. 256K ctx also keeps
  100% experts and the MXFP4 draft head (+96 MiB dedicated MQA scratch).
- **2-GPU GPipe prefill chunk** (`--gpipe-chunk N` or `STRATA_GPIPE_CHUNK=N`): default 2048.
  Valid values are multiples of 64 in 64..2048 (for example 512/1024/1536/2048); invalid
  values fail at startup. Smaller chunks change cuBLAS GEMM shapes and may not be bit-identical.
- **2-GPU `d_R` double buffer** (`--dr-double on|off|auto` or `STRATA_DR_DOUBLE=on|off|auto`):
  default `on` for 2-GPU P2P (the existing behavior; legacy `STRATA_NO_DR_DOUBLE=1` still
  disables it when no explicit mode is given). `auto` is free-VRAM aware: it keeps the second
  buffer only if both stages can still fit all their MoE experts plus a 512 MiB margin after
  every other allocation, otherwise it drops it to reclaim ~72 MiB per GPU.
- **M64 (MG=8) MoE tier** (`--no-moe-m64` or `STRATA_NO_MOE_M64=1`): default enabled at
  T>=1024 when the tile plan fits. Disabling it selects the M16/M32-only planner for A/B;
  per-row numerical paths are unchanged.
- **2-GPU draft split LM-head partial merge** (`--split-lm-draft-partial` or
  `STRATA_SPLIT_LM_DRAFT_PARTIAL=1`): default off, using the existing high-vocab logits P2P
  copy. The opt-in exchanges only 16-byte partial max/sum-exp structs. The draft argmax token
  is exact (same tie-breaking), but confidence `sum_exp` grouping differs from the full-vocab
  kernel, so early-exit decisions near the threshold can differ; the default stays on the
  full-logits path.
- **Decode Q8 MQA `mh_splitkv` split count** (`--decode-mqa-s S` or
  `STRATA_MQA_SPLITKV_S=S`): default 32 for T=1 and 16 otherwise. The override applies to the
  16-head/1-KV-head path for T<=4 and is validated against the `d_dsa_scores` scratch capacity
  for worst-case T=4 (1..512). Changing S changes partial-sum merge order and FP32 rounding,
  so the default is unchanged.
- **TP=2 prefill MoE tiers** (`STRATA_TP2_MOE_M64=1`): default uses the exact M16/M32 grouped
  MXFP4 planner for T > 4 (including ping-pong micro-batches and the MTP MoE path). The opt-in
  adds the 3-tier M16/M32/M64 planner for A/B measurement (#112). The M64 lists occupy the
  upper half of the M32 tile tables, and the flag is ignored with a note when the worst-case
  tile bound exceeds `kMaxMoETiles` or the shapes do not fit. Unset keeps the default path
  unchanged.
- **GDP decode scan column split** (`STRATA_GDP_SCAN_COLS=16|8|4`): default 8 for the
  `qk_d=128`/`v_d=64` decode/verify scan (`gdp_scan_cols_kernel_t<8>`). Each block handles 8
  output columns with 16 threads (2 threads/column, 64 `dk` each), giving 192 blocks
  (grid `(v_heads,8)`) instead of the legacy 96 blocks (`=16`, 16 columns, 32 threads).
  Columns stay 32-byte aligned (one DRAM sector per row). The 32-lane K/Q norm reduction tree
  is reproduced exactly with 16 lanes, and the per-column FP32 state update keeps the same
  operation order, so numerical results match `=16`. `=4` (384 blocks, 8 threads) is slower
  and kept for A/B only. nsys on 2x V100 (prompt_short, 16-token sweep, graph node trace)
  per-launch averages, T=1: 13.08 -> 11.54 us, T=2: 20.32 -> 17.97 us, T=4: 30.92 ->
  26.83 us (`=4`: 13.96 / 20.55 / 31.33 us). Short-prompt 127-token decode in one loaded
  process (two runs; sweep greedy hashes identical `1165d832` for T=1/2/4 across 16/8/4):
  T=1 74.19/75.65 -> 75.45/75.85 tok/s, T=2 107.06/107.91 -> 108.35/108.35 tok/s, T=4
  108.46/109.64 -> 110.02/110.09 tok/s. The MTP rollback snapshot path is compiled out when
  `snap_S` is null (no local-stack spill); snapshot launches keep the same stores (fully
  unrolled, no local-stack copy).

Server endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
`GET /metrics`, `GET /api/stats`, `POST /api/stop`, `POST /api/rebalance`, `GET/POST /settings`,
and static files from `--webui-dir`.

The server binds `127.0.0.1` by default and has no authentication; pass `--host 0.0.0.0`
only on a trusted network. Streaming responses buffer incomplete UTF-8 sequences across
tokens so multi-byte characters are not split into replacement characters. Only one image
per request is supported. OpenAI tool calling (Tekken v15) is implemented; real-client
verification is tracked in issue #54.

## Benchmarks

Standard benchmark (9,746-token real prompt, max-tokens 64, 2x V100-class: V100-PCIE-32GB +
PG500-216, MTP on, expert hit 100%, greedy output bit-identical to baseline):
prefill **4,499 tok/s**, decode **103.4 tok/s** (2026-12-18, main integ11).
Earlier single-GPU measurements: `docs/bench-results/2026-12-18-v100-mistral5-prefill/README.md`.

## Remaining work

- [ ] Tensor/expert-parallel decode (serial layer-split is HBM-bound; exact ceiling ~240 tok/s with MTP)
- [ ] Prefill chunking (2048/4096) and grouped sparse attention (top-2048 overlap 67-96%)
- [ ] Integrate the engine with `strata launch` / app / Terminal model list
- [ ] Multi-image and tool-calling support in the OpenAI server
- [ ] Reference parity tests against ds4 / official Mistral 5 (no parity suite in this repository yet)

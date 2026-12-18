# Mistral 5 (NemoChonk) support

Status: **implemented** as a standalone Linux/CUDA V100 engine (`strata-mistral5`), merged in PR #15.
Prefill optimization follow-ups (#17/#18) are merged. The engine is not yet wired into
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

Server endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
`GET /metrics`, `GET /api/stats`, `POST /api/stop`, `POST /api/rebalance`, `GET/POST /settings`,
and static files from `--webui-dir`.

The server binds `127.0.0.1` by default and has no authentication; pass `--host 0.0.0.0`
only on a trusted network. Streaming responses buffer incomplete UTF-8 sequences across
tokens so multi-byte characters are not split into replacement characters. Only one image
per request is supported, and OpenAI tool-calling parameters are not implemented yet.

## Benchmarks

See `docs/bench-results/2026-12-18-v100-mistral5-prefill/README.md` for measured prefill
throughput on a Tesla V100-32GB (up to ~464-472 tok/s on 4K-8K prompts, 2.18-3.00x over the
initial engine, and ~20x on multi-turn prefix cache reuse).

## Remaining work

- [ ] Issue #20: 2xV100 decode optimizations (MXFP4 MoE HBM2 saturation, T<=4 batched GEMV, MTP graph)
- [ ] Issue #21: 2xV100 prefill optimizations (grouped WMMA bandwidth, 2D conv1d, chunkwise GDP)
- [ ] Integrate the engine with `strata launch` / app / Terminal model list
- [ ] Multi-image and tool-calling support in the OpenAI server
- [ ] Reference parity tests against ds4 / official Mistral 5 (no parity suite in this repository yet)

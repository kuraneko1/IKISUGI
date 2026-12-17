# Mistral 5 (NemoChonk) support plan

Placeholder PR. Implementation to follow.

## Reference implementation

- antirez/ds4 PR #1421: https://github.com/antirez/ds4/pull/1421
  (devteapot, branch `mistral-m5`, unmerged as of 2026-12-18)
- Official checkpoints:
  - https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview (95B / 7B active)
  - https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview (422B / 24B active)

## Architecture (from ds4 PR #1421)

- Wide Residual (3 streams)
- Hybrid Gated DeltaProduct + NoPE MQA with DSA top-2048 sparse indexer
- Latent Shortcut MoE: 512 routed experts, native MXFP4 experts, Q8_0 dense
- MTP head, Pixtral vision, Tekken tokenizer, 1M context

## Why IKISUGI

ds4 has SSD expert streaming (VRAM LRU cache + NVMe pread) but no
CPU/RAM expert offload. IKISUGI/Strata already has pinned host RAM
expert tiering and AVX2 CPU MoE kernels, plus sm_70 tuning for V100.

## TODO

- [ ] Converter: safetensors (consolidated + params.json + tekken.json) to GGUF
- [ ] Gated DeltaProduct layers
- [ ] NoPE MQA + DSA indexer
- [ ] Wide Residual connections
- [ ] Latent Shortcut MoE with MXFP4 experts + RAM/CPU offload tier
- [ ] MTP speculative decoding
- [ ] Pixtral vision
- [ ] Parity tests vs ds4 reference

# Mistral 5 On-Demand Vision from Pinned RAM & MTP Prefill Eviction Analysis (Issue #37)

## Environment
- Host: Z170 (PCIe Gen3 x8 + x8, P2P ON)
- GPUs: Tesla V100-PCIE-32GB (`sm_70`) + Tesla PG500-216 (`sm_70`)
- Model: `NemoChonk.Nano.95BA7B.FP16-MXFP4.gguf` (58.82 GiB)

## Implemented Features
1. **On-Demand Pixtral Vision (`--vision-ondemand`, `--vision-evict-sec <N>`)**:
   - Stages the entire `3.11 GiB` FP16/FP32 Pixtral Vision encoder into a single 256B-aligned **pinned Host RAM slab** (`0.00 GiB` persistent VRAM), reducing `Dense+LMHead` VRAM from `11.07 GiB` to **`7.96 GiB`** (`-3.11 GiB`, freeing ~990 expert slots on 1-GPU V100).
   - **Fast Resident Path + Hysteresis**: When free VRAM >= `3.11 GiB`, DMA-loads the contiguous slab to GPU 0 on first image, keeps it resident for consecutive images (`0 ms` reload), and evicts automatically after `--vision-evict-sec` idle seconds (default `60s`) on text-only prefill.
   - **Zero-VRAM-Pressure Streaming Fallback**: When GPU 0 VRAM is fully occupied by the Expert Cache, automatically falls back to pinned-RAM matrix streaming. The temporary GPU workspace is about **`~67 MiB`** for a 224×224 image and scales with image size (later lifetime-aliased and reused across images in #87/#102).
2. **MTP Prefill Eviction Evaluation (`--mtp-prefill-evict <N>`)**:
   - On 2-GPU V100+PG500, all `14,848/14,848` (100.0%) MXFP4 experts + Vision + MTP + INT8 Draft LMHead already fit in VRAM simultaneously; evicting MTP (`~1.82 GiB` incl. 512 experts) during prefill adds PCIe round-trip overhead (`~500–600 ms` over Gen3 x8) with zero hit-rate gain, so eviction is intentionally disabled by default (`0`) and gated behind `--mtp-prefill-evict <min_tokens>`.

## Measured Results (2x GPU V100 + PG500, `temp=0.0`)
| Mode | Dense+LMHead VRAM | Expert VRAM Residency | 224x224 Image Encode Time | Output Verification |
|---|---:|---:|---:|---|
| `--vision` (resident) | 11.07 GiB | 14,848/14,848 (100.0%) | ~120 ms | Exact |
| `--vision-ondemand` (pinned RAM streaming, ~67 MiB temp buf at 224×224) | **7.96 GiB (-3.11 GiB)** | 14,848/14,848 (100.0%) | **637.5 ms** (incl. 3.11 GiB PCIe DMA) | `"The image is predominantly blue."` (Exact) |

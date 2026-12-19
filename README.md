# IKISUGI


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-Volta%20sm__70-76B900.svg)](docs/NVIDIA_V100.md)
[![Platform](https://img.shields.io/badge/Platform-Linux-blue.svg)]()

[English](README.md) | [日本語](README.ja.md) · [Papers & Algorithms](docs/PAPERS.md) · [Credits](CREDITS.md) · [Upstream Strata README](README_STRATA_UPSTREAM.md) · [License](LICENSE)

**IKISUGI** is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT) with native CUDA
inference engines tuned for **NVIDIA Volta (`sm_70`, Tesla V100 / PG500-216 32GB)**.
One model family = one directory = one dedicated binary; kernels never branch on model identity
(see [docs/MODEL_ADDITION.md](docs/MODEL_ADDITION.md)).

> **Mistral 5 Nano (NemoChonk 95B-A7B) on 2x Tesla V100-class: prefill 4,499 tok/s, decode 103.4 tok/s** (9,746-token prompt, MTP, bit-exact, 2026-12-18)

> [!WARNING]
> This is a personal-rig engine, not a general-purpose runtime. Kernels are Volta-specific
> (FP16 tensor cores, `mma.sync` PTX, SM-count-tuned grids) and require **CUDA 12.x**
> (sm_70 was dropped in CUDA 13). Other GPUs may build but are not tuned or tested.

## Supported models

| Family | Binary | Status | Measured (2026-12-18) |
| --- | --- | --- | --- |
| Mistral 5 Nano / Flash (NemoChonk 95B-A7B / 422B-A24B) | `strata-mistral5` | Nano implemented + measured; Flash shares the code path, untested (weights not yet downloaded). Standalone (not in `strata launch`) | 2x V100-class, 9,746-token prompt: **prefill 4,499 tok/s, decode 103.4 tok/s** (MTP, bit-exact) |
| Qwen3.8-27B QSA v2 | `strata-qsa27b` | Implemented | Single V100 32GB: decode up to 67.6 tok/s (MTP Q8), 1M ctx resident |
| Qwen3.8-Flash-Next / Qwen3.6-35B-A3B | upstream Strata paths | Inherited from upstream | See [docs/MODELS.md](docs/MODELS.md) |
| Inkling-2 / GigaChat4 | `engine/src/inkling2`, `engine/src/gigachat4` | Experimental | See per-model docs |

Details: [docs/MISTRAL5_NEMOCHONK.md](docs/MISTRAL5_NEMOCHONK.md) ·
[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md) · [docs/MODELS.md](docs/MODELS.md)

## Quick start (Mistral 5 / NemoChonk)

Requirements: Linux, 2x Tesla V100 (sm_70) 32GB for the measured setup (single-GPU via RAM arena is unmeasured), CUDA 12.x toolkit.

```sh
# Build
cmake -S engine -B engine/build-mistral5 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=OFF
cmake --build engine/build-mistral5 --target strata-mistral5 -j"$(nproc)"

# Convert official safetensors -> GGUF (dense BF16->FP16, vectors FP32, MXFP4 experts unconverted)
python3 tools/convert_mistral5_to_gguf.py \
  --model-dir /path/to/NemoChonk-MXFP4 \
  --out /path/to/NemoChonk-FP16-MXFP4.gguf --threads 4

# Serve (OpenAI-compatible API + WebUI), 2-GPU layer-split
./engine/build-mistral5/strata-mistral5 --model-dir /path/to/NemoChonk.gguf \
  --gpus 0,1 --split-block -1 --serve 8085 --host 127.0.0.1 \
  --webui-dir terminal/serve/web
```

## Architecture

```mermaid
flowchart LR
    subgraph Models
        M5[Mistral 5 / NemoChonk]
        QW[Qwen3.8 QSA]
        GC[GigaChat4]
    end
    subgraph Binaries["Dedicated binaries (sm_70)"]
        B1[strata-mistral5]
        B2[strata-qsa27b]
        B3[strata-gigachat4]
    end
    M5 --> B1
    QW --> B2
    GC --> B3
    B1 --> VRAM[VRAM experts]
    B1 --> RAM[pinned RAM experts]
    B1 --> SSD[SSD tier]
```


## Design rules

- Exact standard path: greedy output bit-identical to the recorded baseline.
  Approximate variants are flag-gated and recorded separately.
- Native-precision weights stay unconverted (e.g. MXFP4 routed experts);
  conversion tables are documented per model.
- Expert tiering across VRAM / pinned RAM today; SSD tier and frequency-based placement are planned, not implemented.
- Benchmarks follow [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md)
  (matched prompt, token counts, MTP settings, expert hit rate).

## Repository layout

```
engine/src/<model>/   per-family engines (mistral5, qsa27b, qwen35, inkling2, gigachat4)
engine/src/kernels/   shared kernels (used by 2+ families, or they move)
tools/                converters (e.g. convert_mistral5_to_gguf.py)
docs/                 per-model docs, rules, benchmark protocol
terminal/ app/        inherited Strata terminal / desktop app
```

## License

MIT, inherited from upstream Strata. See [LICENSE](LICENSE) and [CREDITS.md](CREDITS.md).
Model weights are not included; download them from the official sources linked in the per-model docs.

# IKISUGI


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-Volta%20sm__70-76B900.svg)](docs/NVIDIA_V100.md)
[![Platform](https://img.shields.io/badge/Platform-Linux-blue.svg)]()

[English](README.md) | [日本語](README.ja.md) · [論文・アルゴリズム](docs/PAPERS.ja.md) · [Credits](CREDITS.md) · [上流Strata README](README_STRATA_UPSTREAM.md) · [License](LICENSE)

**IKISUGI** は [Niko1221/Strata](https://github.com/Niko1221/Strata)（MIT）のフォークで、
**NVIDIA Volta（`sm_70`、Tesla V100 / PG500-216 32GB）** 向けにチューンした
ネイティブCUDA推論エンジン群です。
1モデルファミリー＝1ディレクトリ＝1専用バイナリで、カーネル内ではモデル判別をしません
（[docs/MODEL_ADDITION.md](docs/MODEL_ADDITION.md) 参照）。

> **Mistral 5 Nano（NemoChonk 95B-A7B）、Tesla V100級2枚：prefill 4,499 tok/s、decode 103.4 tok/s**（9,746トークン、MTP、bit-exact、2026-12-18）

> [!WARNING]
> 個人rig専用エンジンで、汎用ランタイムではありません。カーネルはVolta専用
> （FP16 Tensor Core、`mma.sync` PTX、SM数調整グリッド）で、**CUDA 12.x必須**
> （CUDA 13でsm_70は削除）。他GPUではビルドできても最適化・検証はされていません。

## 対応モデル

| ファミリー | バイナリ | 状態 | 実測（2026-12-18） |
| --- | --- | --- | --- |
| Mistral 5 Nano / Flash（NemoChonk 95B-A7B / 422B-A24B） | `strata-mistral5` | Nano実装・実測済み。Flashは同一コード経路だが未検証（重み未取得）。standalone（`strata launch`未統合） | V100級2枚、9,746トークン：**prefill 4,499 tok/s、decode 103.4 tok/s**（MTP、bit-exact） |
| Qwen3.8-27B QSA v2 | `strata-qsa27b` | 実装済み | V100 32GB単体：decode最大67.6 tok/s（MTP Q8）、1M ctx常駐 |
| Qwen3.8-Flash-Next / Qwen3.6-35B-A3B | 上流Strata経路 | 上流から継承 | [docs/MODELS.md](docs/MODELS.md) 参照 |
| Inkling-2 / GigaChat4 | `engine/src/inkling2`、`engine/src/gigachat4` | 実験的 | モデル別ドキュメント参照 |

詳細：[docs/MISTRAL5_NEMOCHONK.md](docs/MISTRAL5_NEMOCHONK.md) ·
[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md) · [docs/MODELS.md](docs/MODELS.md)

## クイックスタート（Mistral 5 / NemoChonk）

要件：Linux、Tesla V100（sm_70）32GB ×2（実測構成。単体＋RAMアリーナは未実測）、CUDA 12.x。

```sh
# ビルド
cmake -S engine -B engine/build-mistral5 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=OFF
cmake --build engine/build-mistral5 --target strata-mistral5 -j"$(nproc)"

# 公式safetensors -> GGUF変換（dense BF16->FP16、ベクトルFP32、MXFP4 expert無変換）
python3 tools/convert_mistral5_to_gguf.py \
  --model-dir /path/to/NemoChonk-MXFP4 \
  --out /path/to/NemoChonk-FP16-MXFP4.gguf --threads 4

# サーバー起動（OpenAI互換API＋WebUI）、2-GPU layer-split
./engine/build-mistral5/strata-mistral5 --model-dir /path/to/NemoChonk.gguf \
  --gpus 0,1 --split-block -1 --serve 8085 --host 127.0.0.1 \
  --webui-dir terminal/serve/web
```

## アーキテクチャ

```mermaid
flowchart LR
    subgraph Models[モデル]
        M5[Mistral 5 / NemoChonk]
        QW[Qwen3.8 QSA]
        GC[GigaChat4]
    end
    subgraph Binaries["専用バイナリ (sm_70)"]
        B1[strata-mistral5]
        B2[strata-qsa27b]
        B3[strata-gigachat4]
    end
    M5 --> B1
    QW --> B2
    GC --> B3
    B1 --> VRAM[VRAM expert]
    B1 --> RAM[pinned RAM expert]
    B1 --> SSD[SSD階層]
```


## 設計ルール

- 標準パスはexact：greedy出力が記録済みベースラインとbit-identical。
  近似変種はフラグ必須で別枠記録。
- ネイティブ精度の重みは無変換（例：MXFP4 routed experts）。
  変換表はモデル別に明記。
- expertは現状VRAM／pinned RAMの2階層。SSD階層と頻度分布による配置は未実装（計画）。
- ベンチは [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md) 準拠
  （プロンプト・トークン数・MTP設定・expert hit率を揃える）。

## リポジトリ構成

```
engine/src/<model>/   ファミリー別エンジン（mistral5、qsa27b、qwen35、inkling2、gigachat4）
engine/src/kernels/   共通カーネル（2ファミリー以上で使うものだけ）
tools/                変換器（convert_mistral5_to_gguf.py等）
docs/                 モデル別ドキュメント、ルール、ベンチ規約
terminal/ app/        上流Strataのターミナル／デスクトップアプリ
```

## ライセンス

MIT（上流Strataから継承）。[LICENSE](LICENSE) と [CREDITS.md](CREDITS.md) 参照。
モデル重みは含まれません。各モデルドキュメントの公式リンクから取得してください。

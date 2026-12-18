# 論文・アルゴリズム・設計リファレンス (`IKISUGI`)

[English](PAPERS.md) | [日本語](PAPERS.ja.md) · [README](../README.md) | [日本語 README](../README.ja.md) · [Credits](../CREDITS.md)

本ドキュメントは、**IKISUGI**（`strata-qsa27b` 推論エンジン ＋ WebUI）に実装されている先行研究・OSS エンジン・アルゴリズム群と、[kuraneko1/IKISUGI#1](https://github.com/kuraneko1/IKISUGI/issues/1) で追跡中の次期研究トラックを体系的に整理したリファレンスです。

> **範囲について:** セクション 1〜4 は IKISUGI（`main`・`feat/fore-mtp-dfly2`・`feat/262k-accuracy-speed`）に**実装済み**の技術と原典論文を、セクション 5 は現在検証中の**研究ロードマップ（未実装候補）**を記載しています。

---

## 1. ベース推論エンジン・CUDA カーネル参照元（実装済み）

| システム / 論文 | 一次ソース | IKISUGI における役割 |
| --- | --- | --- |
| **Strata (`Niko1221/Strata`)** | [Strata-Paper.pdf](paper/Strata-Paper.pdf) · [GitHub](https://github.com/Niko1221/Strata) | MIT ライセンスのベース推論エンジン。Fork F4 Interleaved MMVQ (`native_mmvq_il`)、`gigachat4` 融合最適化（層跨ぎ `Add + RMSNorm`、`SwiGLU + Q8_1`）、`hy4_spec` コストモデル適応検証コントローラ＋指数バックオフ、`--serve` 常駐プロトコル、および Python API/WebUI 基盤 ([`terminal/serve/server.py`](../terminal/serve/server.py)) を継承。 |
| **ninfer-volta** | [drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta) | Volta (`sm_70`) V100 最適化手法：GDN `commit_verify` を次ラウンドのドラフト生成と並列化する非同期サイドストリーム (`st_gdn`)、`__ldcs` ストリーミング読込、ピン留めホスト転送、CUDA Graph キャプチャ、および `HMMA.884` チャンク GDN 設計指針。 |
| **Basalt** | [jesdga95/basalt](https://github.com/jesdga95/basalt) | Qwen3.8-27B 向け 16 トークン・チャンク Tensor Core GDN プリフィル (`gdn_prompt.hpp`) および Hy4-Flash DFly2 カーネル構造。 |
| **llama.cpp & Qwen3.8-27B-QSA-llama.cpp** | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) · [kuraneko1/Qwen3.8-27B-QSA-llama.cpp](https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp) | GGUF 量子化形式（`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `Q8_1`）および QSA v2 の精度・速度比較基準。 |
| **vLLM & SGLang (`Hy4-flash`)** | [vllm-project/vllm](https://github.com/vllm-project/vllm) · [sgl-project/sglang](https://github.com/sgl-project/sglang) | 本番 `dfly` / `DFLY` 投機デコードの動作仕様：ターゲット疎 KV スロット共有、ドラフター専用 KV ゼロ設計、アンカー＋並列穴埋めレイアウト、無損失検証契約。 |

---

## 2. ハイブリッド線形・疎アテンション基盤と超長文安定化（実装済み）

| 論文 / ソース | 学会・リンク | 主な機構と IKISUGI での実装内容 |
| --- | --- | --- |
| **Gated Delta Networks: Improving Mamba2 with Delta Rule** | Yang et al., ICLR 2025 · [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Gated DeltaNet (GDN) の更新則とチャンク並列 WY 表現を定式化。[`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh) にて 48 層の GDN に対し、16 トークンチャンクの Volta `HMMA.884` (`wmma::mma_sync`) 192-CTA プリフィル再帰と融合 4-tap Conv1D/SiLU/QK-L2Norm を実装。 |
| **On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability** | [arXiv:2608.30320](https://arxiv.org/pdf/2608.30320) · [HF: Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | ターゲットとなる 64 層 3:1 ハイブリッド構造（`48 GDN + 16 QSA`, `hidden=5120`, `24Q / 4KV`, `head_dim=256`, `rope_dim=64`, `attn_output_gate`, ネイティブ `blk.64` MTP）。 |
| **Efficient Streaming Language Models with Attention Sinks (StreamingLLM)** | Xiao et al., ICLR 2024 · [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | 文頭の「Sink トークン」が超長文アテンションの安定化に不可欠であることを実証。QSA インデクサの加算ピン留め（`--idx-pin-sink 4 --idx-pin-recent 32`）および `blk.64` MTP Sink+Window リング（`--mtp-ring-sink 64 --mtp-ring-win 2048`）の根拠。 |
| **Native Sparse Attention (NSA)** & **QSA Indexer Suite** | Yuan et al., ACL 2025 · [arXiv:2502.11089](https://arxiv.org/abs/2502.11089) · [qsa-indexer-forge](https://github.com/kuraneko1/qsa-indexer-forge) · [qsa-bench-240](https://github.com/kuraneko1/qsa-bench-240) | ハードウェア整合ブロック疎アテンション（`block=4`、Top-512 内部ブロック＋排他的 Sink 4＋直近 32 = `Pin548`、直近優先タイブレーク）と 16K〜192K 構造化リコール評価ベンチマーク。 |
| **Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer** | [arXiv:2611.12127](https://arxiv.org/pdf/2611.12127) | BF16 再帰状態の丸め誤差蓄積が長文推論の劣化や思考トークン膨張を引き起こすことを解明。`feat/262k-accuracy-speed` Phase 1 で GDN 状態を完全 FP32 化（計 `144 MiB` = `3.00 MiB/層`、文脈長非依存）する直接根拠となった。 |
| **Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention** | [arXiv:2611.21917](https://arxiv.org/pdf/2611.21917) | 疎ブロック選択の劣化が一部の敏感なヘッド・層に集中することを特定。層別スワップバック実測と合わせ、Phase 3 の無学習・選択的教師 GQA 置換（`--teacher-gguf --gqa-layers top5\|top8\|top13`）の根拠となった。 |
| **StreamIndex: Memory-Bounded Compressed Sparse Attention via Streaming Top-k** | [arXiv:2605.02568](https://arxiv.org/abs/2605.02568) | インデクサ鍵キャッシュのストリーミング／リング化によりメモリを上限拘束する手法。IKISUGI Milestone 14-5 の `idx_k_pre` リングバッファ（`ctx=1M` で `-3.98 GiB`）と同系統の設計。 |
| **LongCat Recall Sparse Attention** | [arXiv:2611.27233](https://arxiv.org/pdf/2611.27233) | 疎 Top-k 選択下での長距離リコール劣化を防ぐ鍵構造・検索共設計。IKISUGI の `Pin548` およびハイブリッド教師 GQA 回復を補完。 |

---

## 3. Multi-Head Latent Attention (MLA)・事後蒸留・KV 量子化（実装済み）

| 論文 / ソース | 学会・リンク | 主な機構と IKISUGI での実装内容 |
| --- | --- | --- |
| **DeepSeek-V2** | DeepSeek-AI · [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | 圧縮潜在 KV（`c_kv`）・分離 RoPE 鍵（`k_rope`）・推論時行列吸収（$W_Q W_{UK}^T$, $W_{UV} W_O$）からなる MLA 原論文。 |
| **MLAfication: Efficiently Enabling High-Fidelity MLA for Modern LLMs** | [arXiv:2610.17202](https://arxiv.org/abs/2610.17202) · [JT-Ushio/MLAfication](https://github.com/JT-Ushio/MLAfication) | `QKNorm` と MLA 行列吸収の非互換問題を **Calibrated KNorm** と QKV 限定 PEFT 蒸留で解決。IKISUGI の **Exact pre-quant FP32 KNorm**（`mla_k_inv_rms` を吸収済み MLA カーネルに厳密適用）の直接の土台。 |
| **TransMLA: Multi-Head Latent Attention Is All You Need** | NeurIPS 2025 · [arXiv:2502.07864](https://arxiv.org/abs/2502.07864) | Balanced KV-PCA・Partial-RoPE 整合・同一 KV 予算下で MLA が GQA を厳密包含する数学的証明を提供。 |
| **MHA2MLA** | ACL 2025 · [arXiv:2502.14837](https://arxiv.org/abs/2502.14837) | Partial-RoPE 除去と結合 KV-SVD による学習済みモデルの事後 MLA 変換の先駆研究。 |
| **X-EcoMLA: Upcycling Pre-Trained Attention into MLA** | [arXiv:2503.11132](https://arxiv.org/html/2503.11132v3) | 特異値分布に応じて層ごとに潜在ランクを変える **Dynamic Rank Selection** が一律ランクより優れることを実証。IKISUGI (`main` `a266a4e`) で `{256, 384, 512}` の層別可変ランク対応（例: 平均 `384.0`, 最大 `512`）として実装。 |
| **Attention Editing: A Versatile Framework for Cross-Architecture Attention Conversion** | [arXiv:2604.05688](https://arxiv.org/abs/2604.05688) | GQA→MLA 変換における 2 段階プログレッシブ蒸留（層ローカル Teacher Forcing → モデル全体 KL 蒸留）を確立。 |
| **QuantMLA: Function-Aligned Dual-Path Quantization for Low-Bit MLA KV Caching** | [arXiv:2609.36760](https://arxiv.org/pdf/2609.36760) | 内容潜在 `c_kv` は `Q4_0`/`INT4` まで圧縮可能である一方、位置回転鍵 `k_rope` は高精度（`Q8_0`/`FP16`）を保つべきことを解明。IKISUGI で `Q4_0`/`Q8_0` `c_kv` + `Q8_0`/`FP16` `k_rope`（`Q4_0/Q8_0` で **7.88 KiB/tok**、256K 全体で `1.97 GiB`）として実装。 |
| **RAQ-MLA: Role-Aware Quantization for Multi-Head Latent Attention Caches** | [arXiv:2610.33625](https://arxiv.org/html/2610.33625v1) | `c_kv` と `k_rope` の役割差に応じた量子化精度配分を定式化し、`--mla-kv-q8` や `--mla-krope-q8` / `--mla-krope-fp16` の分離制御を理論的に裏付け。 |
| **Vortex** | [alphaXiv:2606.06453](https://www.alphaxiv.org/abs/2606.06453) | MLA＋8-bit KV＋疎インデクサ 2 段階分離向けカスタム CUDA デコードカーネル設計。IKISUGI のインデクサ分離＋Split-K Shared-KV WMMA MLA カーネル設計の参考元。 |
| **KV-Kaizen** | [alphaXiv:2609.37988](https://www.alphaxiv.org/abs/2609.37988) | 同一 4× KV 圧縮予算で Precision・Rank (MLA)・Depth (CLA) を比較し、Rank＋Precision が層間共有単独（CLA）を大幅に上回ることを実証。 |
| **GigaChat 4** & **Artem0906 Hybrid QSA-MLA** | [Tech Report](https://giga.chat/blog/en/posts/gigachat-4-tech-report) · [HF Model](https://huggingface.co/Artem0906/Qwen3.8-Flash-Next-hybrid-attention) | GigaChat 4 は 3:1 GDN+MLA/DSA 構成（`kv_lora_rank=512, rope_dim=64`）の本番例。Artem0906 は Qwen3.8 QSA→MLA の層ローカル蒸留＋Tail Fine-tuning を 512K で実証。 |

---

## 4. 投機的デコード — MTP・DFly2・木検証・無損失サンプリング（実装済み）

| 論文 / ソース | 学会・リンク | 主な機構と IKISUGI での実装内容 |
| --- | --- | --- |
| **Fast Inference from Transformers via Speculative Decoding** | Leviathan et al., ICML 2023 · [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | ドラフト生成＋並列検証＋棄却サンプリングにより、ターゲット分布を数学的に不変のまま高速化する基礎論文。 |
| **Accelerating Large Language Model Decoding with Speculative Sampling** | Chen et al., 2023 · [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) | GPU 無損失投機サンプリング（`engine/src/kernels/cuda/sampler.cu`）で採用している受理・残差再サンプリング則の原典。 |
| **DeepSeek-V3 Technical Report (Multi-Token Prediction)** | DeepSeek-AI · [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | 外部ドラフター不要のネイティブ単層 MTP（`blk.64`, `--mtp` / `--mtp-k 1..5`, 重み `+330 MB`）と `mtp_kv_only` 厳密同期の根拠。 |
| **DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity** | Tencent · [arXiv:2611.34776](https://arxiv.org/abs/2611.34776) | [`dfly2_drafter.cuh`](../engine/src/qsa27b/dfly2_drafter.cuh) に実装したブロック並列ドラフター中核：**KV Share**（層 51/55/59）、**Index Share**、**Gated Anchor Fusion** (`eh_proj`)、**Intra-block Hidden Correction** (`hidden_corr`) によりドラフター専用 KV・プリフィルともにゼロを実現。 |
| **AngelSpec** & **Hunyuan Hy4-Flash** | [arXiv:2607.25852](https://arxiv.org/pdf/2607.25852) · [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec) · [Hy4-flash](https://github.com/Tencent-Hunyuan/Hy4-flash) | DFly2 学習（LK-DPACE オンライン蒸留）および疎アテンション本番実装群。Strata の `hy4_spec` 適応コントローラ＋指数バックオフと組み合わせて統合。 |
| **Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement (RSD)** | Jeon et al., 2024 · [arXiv:2402.14160](https://arxiv.org/abs/2402.14160) | Phase 2 で実装した Sampled FoRE `2a`/`2a-mtp` 向け非復元逐次棄却サンプリング (**`RRSw2`**) の直接の理論原典。`--rrsw-self-test` 全 5 レジームで `tv_ana <= 1.57e-08 < 1e-6` の無偏性を検証済み。 |
| **Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding** | Chen et al., NeurIPS 2024 · [arXiv:2402.12374](https://arxiv.org/abs/2402.12374) | 木構造検証の深さ・分岐幅とハードウェア verify コストの最適化理論。FoRE 2 分岐木および分岐ゲート設計の参考元。 |
| **SpecTr: Fast Speculative Decoding via Optimal Transport** | Sun et al., ICLR 2024 · [arXiv:2310.15141](https://arxiv.org/abs/2310.15141) | 複数ドラフト候補の最適輸送／逐次検証理論。`RRSw2` 多枝検証の理論的補完。 |
| **MagicDec** & **LongSpec** | [arXiv:2408.11049](https://arxiv.org/abs/2408.11049) · [arXiv:2502.17421](https://arxiv.org/abs/2502.17421) | 長文推論ではドラフター KV を Sink＋Sliding-Window で定数上限化しないと検証利得が相殺されることを証明。Phase 1 の `blk.64` **MTP Sink+Window リング**（`S=64, W=2048`、256K 時 `mtp1` `11.88 ms → 0.72–0.77 ms`）の直接根拠。 |
| **Draft Less, Retrieve More: Hybrid Tree Construction for Speculative Decoding (Graft)** | [arXiv:2605.20104](https://arxiv.org/pdf/2605.20104) | 高精度な先頭トークン予測と軽量な並列継続ドラフトを組み合わせるハイブリッド木構築法。`blk.64` MTP-1（1 語目＋第 2 候補分岐）と DFly2（並列穴埋め）を組み合わせた **FoRE (`1b` / `2a` / `2a-mtp`)** の基盤概念。 |

---

## 5. 次期研究トラック・ロードマップ（検証中・未実装）

> **ステータス:** 以下の論文群は**まだエンジン本編には未実装**であり、[kuraneko1/IKISUGI#1](https://github.com/kuraneko1/IKISUGI/issues/1) で評価ゲートと実装是非を追跡している研究候補です（詳細は `feat/262k-accuracy-speed` ブランチの `docs/research/2026-12-02-deep-research-comprehensive/` に収録）。

### 5.1 KV 増ゼロ精度改善・回転量子化・超長文外挿

| 論文 / ソース | リンク | IKISUGI での検討目的 |
| --- | --- | --- |
| **RoLaQ: Joint Rotation and Range Calibration for 2-Bit KV Caches in MLA** | [arXiv:2610.20686](https://arxiv.org/abs/2610.20686) | 直交回転行列を推論前に `w_dkv` / `w_uk` / `w_uv` へオフライン吸収し、推論コスト増ゼロで `c_kv` 低ビット量子化（`IQ4_NL` / 2–4 bit）の外れ値を分散抑制。 |
| **FlagRot: Selective Rotation for Low-Bit KV Caches** | [arXiv:2611.03992](https://arxiv.org/pdf/2611.03992) | 外れ値チャネルに限定した選択的回転による低ビット KV キャッシュ劣化抑止。 |
| **STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization** | [arXiv:2609.38169](https://arxiv.org/pdf/2609.38169) | DeltaNet 再帰状態の層別・時刻別量子化感度解析（FP32 vs 確率的丸め）。 |
| **KVPath: Connecting Key-Value Representations Across Transformer Layers** | [arXiv:2611.16072](https://arxiv.org/html/2611.16072v1) | 単純 CLA の代わりに層間残差デルタ $\Delta c_{KV}$ のみ追加保持する高精度 KV 圧縮。 |
| **Opal: On-Policy Attention Linearization** | [arXiv:2609.31947](https://arxiv.org/html/2609.31947v1) | 生徒モデルの自己生成軌跡上で教師採点する On-Policy 自己蒸留により、GDN+Attention ハイブリッドの長文状態ドリフトを抑制。 |
| **KV-Lingo: Learning KV-Cache Translators with Distillation** | [arXiv:2609.32610](https://arxiv.org/html/2609.32610v1) | 要素誤差ではなく次トークン KL 一致で学習する凍結モデル間 KV キャッシュ変換。 |
| **TreeWY: Speculative Verification for Gated DeltaNet Hybrids** | [arXiv:2608.20961](https://arxiv.org/pdf/2608.20961) | GDN 木検証のチャンク WY 化による多枝検証（`T > 6`）高速化。 |
| **YaRN: Efficient Context Window Extension of Large Language Models** | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) | 256K 超〜1M 運用時に全 13 RoPE サイト＋DFly2＋MTP＋インデクサへ静的 YaRN (`s=4`) を同期接続する拡張。 |

### 5.2 Looped Transformer × MLA（単機 V100 展開研究）

| 論文 / リポジトリ | リンク | IKISUGI での検討目的 |
| --- | --- | --- |
| **TALA: Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents** | [arXiv:2611.39694](https://arxiv.org/abs/2611.39694) | 全層共有 **Base** ラテント＋層別極小 **Stage** ラテントの 2 項行列吸収。非 Looped ($R=1$) でも独立 MLA を NIAH `+14.76 pt` 上回り、`TALA+SWA` にも対応可能。 |
| **`Looped-Qwen3.8-27B` (`jasontitus/loopedqwen`) & `LoopCD-Hidden`** | [GitHub](https://github.com/jasontitus/loopedqwen) · [HF Adapter](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) · [arXiv:2610.02185](https://arxiv.org/abs/2610.02185) | `Qwen3.8-27B` の 3 ゾーン分割ループ（`prelude L0..23` 1× / `core L24..39` × $T$ / `coda L40..63` 1×）＋`LoopCD-Hidden` 外挿。DFly2 ペア層 (`L51/55/59`) がループ外 `coda` に残るため現行アーキテクチャと両立しやすい。 |
| **LoopRes: Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals** | [arXiv:2611.31094](https://arxiv.org/abs/2611.31094) | Attention Residuals＋ループ識別キー＋直近残差窓 ($W=2..3$) により、同計算量で部分コア反復が全層反復を上回ることを実証。 |
| **Looped Latent Attention (LLA)** | [arXiv:2607.15456](https://arxiv.org/html/2607.15456v2) | 反復（ループ）軸方向の低ランク性を利用した SVD＋蒸留 KV 圧縮コーデック。 |
| **Scaling Looped MoE Language Models** | [arXiv:2611.34276](https://arxiv.org/abs/2611.34276) | MLA/KDA バックボーンにおけるゲート融合・Prelude→Coda 残差接続設計。 |
| **MoLT / U-MoLT (Mixture-of-Loops Transformer)** | [hustvl/MoLT](https://github.com/hustvl/MoLT) | `MoLA` 過去メモリ注意により、継続事前学習ベースで「`1×` 遅延・`1×` 永続 KV」のまま知能を引き上げる長期候補。 |
| **Floodgates: Looped Models are Fast Multi-Token Predictors** | [arXiv:2611.33896](https://arxiv.org/abs/2611.33896) | 単一共有 KV キャッシュと完全両立する、ドラフター不要・浅ループ自己投機ブロック検証。 |
| **CDB: Depth-adaptive Inference via Continuous Depth Batching** | [arXiv:2608.09444](https://arxiv.org/abs/2608.09444) | トークン別早期終了スケジューリング理論および非ループ部 ($F_0$) が加速上限に与える制約解析。 |

---

## 6. 実装コンポーネント × 原典論文対応表 (`strata-qsa27b`)

| IKISUGI カーネル / フラグ / 機構 | 対応論文・ベース実装 | 実装上の要点 |
| --- | --- | --- |
| `k_gdn_wy_recur` / `k_gdn_seq` (FP32 状態, 192-CTA WMMA WY) | [GDN (`2412.06464`)](https://arxiv.org/abs/2412.06464), [Basalt](https://github.com/jesdga95/basalt), [ninfer-volta](https://github.com/drcain1/ninfer-volta), [Lost in Rounding (`2611.12127`)](https://arxiv.org/pdf/2611.12127) | 完全 FP32 再帰状態（`144 MiB`）、`st_gdn` 非同期オーバーラップ、レジスタスピル `0`。 |
| `k_qsa_mla_*` + `mla_k_inv_rms` + 層別可変ランク | [DeepSeek-V2 (`2405.04434`)](https://arxiv.org/abs/2405.04434), [MLAfication (`2610.17202`)](https://arxiv.org/abs/2610.17202), [X-EcoMLA (`2503.11132`)](https://arxiv.org/html/2503.11132v3), [Vortex (`2606.06453`)](https://www.alphaxiv.org/abs/2606.06453) | 量子化前厳密 FP32 KNorm と `{256, 384, 512}` Volta WMMA 吸収カーネル。 |
| `--mla-krope-q8` / `Q4_0` `c_kv` | [QuantMLA (`2609.36760`)](https://arxiv.org/pdf/2609.36760), [RAQ-MLA (`2610.33625`)](https://arxiv.org/html/2610.33625v1) | 合計 `7.88 KiB/tok`（`256K` で `1.97 GiB`、単機 V100 32GB で `1M` 収容）。 |
| `--idx-pin-sink 4 --idx-pin-recent 32` + `idx_k_pre` リング | [StreamingLLM (`2309.17453`)](https://arxiv.org/abs/2309.17453), [NSA (`2502.11089`)](https://arxiv.org/abs/2502.11089), [StreamIndex (`2605.02568`)](https://arxiv.org/abs/2605.02568) | `Pin548` で 128K スタター解消、`idx_k_pre` リングで `1M` 時 `-3.98 GiB` 削減。 |
| `--mtp-ring-sink 64 --mtp-ring-win 2048` | [DeepSeek-V3 (`2412.19437`)](https://arxiv.org/abs/2412.19437), [MagicDec (`2408.11049`)](https://arxiv.org/abs/2408.11049), [LongSpec (`2502.17421`)](https://arxiv.org/abs/2502.17421) | `256K` 時 `mtp1` を `11.88 ms → 0.72–0.77 ms` へ短縮し、`+420 MiB` VRAM 節約。 |
| `--dfly2` / `--dfly2-q8` / `--draft-vocab-file` | [DFly2 (`2611.34776`)](https://arxiv.org/abs/2611.34776), [AngelSpec (`2607.25852`)](https://arxiv.org/pdf/2607.25852), [Strata](https://github.com/Niko1221/Strata) | 層 51/55/59 での KV/Index 共有＋`hy4_spec` 適応コントローラ。 |
| `--fore-mode 1b\|2a\|2a-mtp` + `RRSw2` | [Graft (`2605.20104`)](https://arxiv.org/pdf/2605.20104), [RSD (`2402.14160`)](https://arxiv.org/abs/2402.14160), [Sequoia (`2402.12374`)](https://arxiv.org/abs/2402.12374), [SpecTr (`2310.15141`)](https://arxiv.org/abs/2310.15141) | `blk.64` MTP-1 による 1 語目／分岐生成＋DFly2 並列穴埋め＋無偏 `RRSw2` 検証。 |
| `--teacher-gguf --gqa-layers top5\|top8\|top13` | [Lost in a Few Heads (`2611.21917`)](https://arxiv.org/pdf/2611.21917), [LongCat (`2611.27233`)](https://arxiv.org/pdf/2611.27233) | 無学習で精度影響上位の QSA 層を `Q8_0` 教師 GQA へ差し戻し。 |

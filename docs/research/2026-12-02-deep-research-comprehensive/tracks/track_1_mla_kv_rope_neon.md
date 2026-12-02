# DeepResearch Track 1 (DR-1): Volta V100 (`sm_70`) 向け Training-Free & Calibration-Only MLA / KV / RoPE / 重み精度回復 徹底調査レポート

> **対象システム（ベースライン）**
> - **モデル**: `Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf`（64層＝GDN 48層 + QSA v2 Sparse-MLA 16層 `il ∈ {3,7,...,63}`、`alloc_5_6_5_keep59`: `256×5 / 384×6 / 512×5`、$\sum R = 6,144$・`avg_rank=384, max_rank=512`、`kQsaBlock=4, kQsaTopBlocks=512`（最大 2,048 選択トークン＋causal tail）、`c_kv = Q4_0`（32要素=18 B）、`k_rope = Q8_0`（4 KVヘッド×64次元=272 B）、Exact KNorm `inv_rms`（FP32×4=16 B）、内蔵 `blk.64` MTP）＋ `DFly2` (`p4`/`p5`) ＋ `FoRE`
> - **ハードウェア制約**: 単機 Tesla V100 32GB (`sm_70`, HBM2 900 GB/s, **SMEM 上限 96 KB = `98,304 B`**, FP16 TensorCore `HMMA.884`・INT8 `dp4a` のみ、**ネイティブ BF16 / FP8 / INT4-TC / 1-bit `bmma` なし**、SFU は FP32 の 1/4 帯域)
> - **1M コンテキスト (`ctx = 1,048,576`, `chunk = 512`) 実測ベースライン**（`IKISUGI-phase0` HEAD `feat/fore-mtp-dfly2`, `Gemm::init` scratch 回収済み）:
>   - B4 MLA KV 総量: `8,064 B/tok` = **`7.8750 GiB`**（`c_kv Q4_0` `3.3750 GiB` + `k_rope Q8_0` `4.2500 GiB` + `k_inv_rms F32` `0.2500 GiB`）
>   - 空き VRAM: **`5.72 GiB`**（1M + DFly2-Q8）/ **`3.23 GiB`**（1M + FoRE: DFly2-Q8 + MTP `blk.64` KV `Q8_0/Q8_0`）
> - **封印 `test100` (`mla_v3/test`, 131,392 tok) 精度ベースライン**:
>   - `B4 (q4_0/q8_0)`: Macro KL = **`0.02761`**, Macro Top-1 = **`92.80%`**（Chat KL `0.02373 / 94.79%`, Plain KL `0.03343 / 89.80%`, `recall` Top-1 **`87.36%`**）
>   - `B4 (q8_0/q8_0)`: Macro KL = **`0.02665`**, Macro Top-1 = **`93.20%`**（`recall` Top-1 **`89.04%`**）→ **Q4 量子化単体の劣化は Macro KL `+0.00096 nat`、`recall` Top-1 `-1.685 pt`**。

---

## 0. Tier 分類定義（全手法共通）

本レポートでは、すべての手法を以下の 4 段階に厳密分類する（アルゴリズム側の要件とエンジン側の実装要件が異なる場合は両方を併記し、実戦配備に必要な総合 Tier を明示する）。

| Tier 記号 | 定義 |
|---|---|
| **`[L0: 完全追加学習なし]`** | 勾配更新ゼロ・キャリブレーション順伝播ゼロ。解析的変換・固定コードブック・推論時パラメータ変更・バグ修正のみで即時適用可能。 |
| **`[L1: キャリブレーションのみ (Zero-Backprop Post-hoc)]`** | 少量データでの順伝播統計（活性化共分散・Cholesky 白色化・分散グループ化・閉形式 Ridge 回帰・進化的探索・層別感度測定）のみ。**逆伝播（SGD/Adam）不使用**。軽微な既存カーネル拡張（LUT 参照や層別 `Q8_0` フラグ分岐など、SMEM 構造や KV 固定ストライドを壊さない改修）を含む場合は「`[L1]` + 軽微カーネル変更」と明記。 |
| **`[L2: エンジン大改修]`** | `IKISUGI-phase0` の KV キャッシュ物理レイアウト刷新・可変長スパース格納・新規 CUDA 量子化/アテンションカーネル（例: 1-bit QJL 射影、オンライン極座標、per-channel K 転置、DCA チャンク位置再マッピング、`R>512` 向け SMEM 分割タイリング等）を要する。 |
| **`[L3: モデル大改修]`** | 逆伝播を伴う継続学習・LoRA/PEFT 蒸留・Cayley/Riemannian 回転学習・LongRoPE2 混合文脈学習・SSMax 事前学習等を要する。 |

---

## 1. エグゼクティブサマリー：実コード監査で判明した 6 大クリティカル・ファクト

既存サーベイ `S1–S69`（`/home/ryu/projects/qsa-mla/docs/SOURCES.md`）を超える 2024–2026 文献群と、`IKISUGI-phase0` 実コード（`qsa27b_kernels.cuh` / `qsa27b_engine.cu` / `qsa27b_hmma.cuh` / `dfly2_drafter.cuh`）および `qsa-mla` 学習コード（`train_phase1_local.py` / `transplant_mla_gguf.py`）の突き合わせにより、以下の **6 つの決定的事実** が確定した。

1. **【発見 1：最大 ROI】B4 は既に全次元密 Haar 直交回転済み → `Q4_0` を `IQ4_NL`（またはガウス最適 16 値 LUT）へ置換するだけで VRAM `+0.00 GiB`・SMEM `+0 B` のまま量子化 MSE を約 30–50% 削減可能**
   - `train_phase1_local.py:522-526` で B4 は既に全次元 $R \times R$ QR Haar ランダム直交回転（`rot_seed=20261201`）を `w_dkv / w_uk / w_uv` に吸収済み。したがって単純なランダム回転追加（QuaRot 単体）は効果が重複する。
   - 一方、高次元 Haar 回転後の `c_kv` 座標は球面上の測度集中により **ほぼ i.i.d. ガウス分布 $\mathcal{N}(0, \sigma^2)$** になるにもかかわらず、現行 `k_mla_kv_write` は **均一線形量子化 `Q4_0`** を使っている。ガウス分布に対する 4-bit 非線形コードブック（`IQ4_NL` / `NF4` / `TurboQuant_mse` 4-bit Lloyd-Max）は同一 18 B/32 要素構造のまま SQNR を約 2–3 dB（MSE 約 30–50%）改善でき、`kQsaIq4nlTable[16]` は既に `qsa27b_hmma.cuh:23-25` に定義済み。さらにデコード時は `__shfl_sync` ワープシャッフルで SMEM `+0 B` で実行可能。
2. **【発見 2：SMEM ハード上限】`R = 512` が `sm_70` 96 KB SMEM での厳密上限（`R = 640` はアーキテクチャ書き換え必須）**
   - `mla_flash_wmma_smem_bytes<R>()`（`qsa27b_kernels.cuh:3783-3793`）の正確な式は **`112 * R + 36,288 B`**。
   - `R = 256` で `64,960 B`、`R = 384` で `79,296 B`、**`R = 512` で `93,632 B`（残余わずか `4,672 B`）**。`NV = R/64`（`R % 64 == 0` 制約）により、**`R = 576` (`100,800 B`)・`R = 640` (`107,968 B`) は `98,304 B` 上限を超過しコンパイル/起動不可**。同様に `QJL` の `S q_lat` SMEM 展開（`+24,576 B`）や `GEAR`（`r_g >= 5` で `+5,120..16,384 B`）も `R = 512` では SMEM 溢れで即死する。
3. **【発見 3：オフライン変換吸収の罠と可換性】任意可逆行列 $M$ は `Exact KNorm` と `DFly2` をコード変更ゼロで完全透過するが、非直交 $M$ は `attn_v_b.weight` の `Q8_0` 量子化を破壊する**
   - `qsa27b_engine.cu:568-579` は `w_uk_raw` を `attn_k_b / gamma_nope` から復元しており、`DFly2`（`dfly2_drafter.cuh:755-844, 958-1037`）もターゲットの `w_kb_paired` / `w_vb_paired` 経由でのみ `c_kv` を参照するため、任意の可逆変換 $M$（$W_{\text{dkv}}' = M W_{\text{dkv}}$, $W_{\text{kb}}' = M^{-T} W_{\text{kb}}$, $W_{\text{vb}}' = W_{\text{vb}} M^{-1}$）は **エンジン無改修 (`[L0]`) かつ DFly2 100% 透過**。
   - **ただし致命的な罠**：`attn_v_b.weight` は GGML 形状 `[R, 256, 4]` のため、**`Q8_0` の 32 要素ブロック軸が `R` 軸と一致**する。したがって条件数 $\kappa(M) \gg 1$ の対角スケーリング（SmoothQuant/AWQ）や非直交アフィン（FlatQuant）を `c_kv` へ吸収すると、32 要素ブロック内で `W_vb M^{-1}` のスケール差が拡大し `Q8_0` 精度が劣化する。安全なのは **直交変換 $Q$（$\kappa=1$）** および **ブロック 32 単位の分散グルーピング＋ブロック対角 $H_{32}$ / 静的 FlagRot** のみ。
4. **【発見 4：1M RoPE の FP32 精度劣化バグと潜在 NaN ハザードを発見】**
   - 現行 13 箇所の RoPE カーネル（`k_mla_q_prep:2876`, `k_mla_kv_write:3055` 等）は `(float)pos * powf(base, -2.0f * p / n_rot)` を FP32 で計算。**`pos = 1,048,575`（`2^20 - 1`）では FP32 ULP が `0.0625–0.125 rad`（`3.58°–7.16°`）に達し、$p=1$ で既に `0.0249 rad`（`1.43°`）の位相ドリフトが発生**。`double` 演算＋`fmod(..., 2π)`（`[L0]` 修正）が 1M 精度の必須前提。
   - また `DFly2Runtime::rope_base`（`dfly2_drafter.cuh:176`）が `1e7f` ハードコードで `model.rope_base` と未同期。さらに `k_mla_kv_write:2996,3016,3073,3085` に `65504.0f` クランプがなく、極端外れ値時に `__float2half` が `Inf` 化しデコード時 `(8-8)*Inf = NaN` を生むリスクがある。
5. **【発見 5：QSA 疎アテンション（Top-K=2,048）× YaRN `mscale` / `log_n` の構造的不整合】**
   - QSA v2 は 1M でも本体アテンションの可視集合が最大 `512×4 = 2,048` トークン＋causal tail に固定されるため、密アテンション前提の **`log_n(pos)` を本体アテンションへそのまま掛けると 2,048 トークン上で softmax が過先鋭化**する。長文で分母膨張（attention fading）が起きるのは 250K ブロックを走査する **QSA Indexer 側**である。
   - YaRN の `mscale`（$s=4$ で `1.1386`, $mscale^2 \approx 1.2965$）を `q_rope / k_rope`（64 次元 = 25%）だけに掛けると、`c_kv`（192 次元 = 75%）との比率が歪み、かつ `Exact KNorm` 前適用なら `inv_rms` に相殺される。**`mscale^2` は全次元共通の softmax `scale` 側（または `q_rope` と `q_nope` の双方）に掛けるべき**。
6. **【発見 6：最敏感 4 層の `c_kv` 選択的 `Q8_0` 化は `+0.75 GiB` @ 1M で FoRE 共存可能】**
   - B4 の `recall` Top-1 劣化（`-1.685 pt`）の主要因は `Q4_0` 量子化。`qsa27b_engine.cu:695` のグローバル `bool mla_kv_q8` を 16 層配列化するだけで、Swap-Back 最敏感 4 層（`L27(256), L47(384), L35(512), L43(384)`）の `Q8_0` 化が **`+0.7500 GiB` @ 1M**（FoRE 残 **`+2.48 GiB`** / DFly2 残 **`+4.97 GiB`**）で収まる。DFly2 単体構成なら全 16 層 `Q8_0`（`+3.00 GiB`, 残 `+2.72 GiB`）すら余裕で入る。

---

## 2. 全手法 検証済み統合比較表（Tier `[L0]`–`[L3]` × `sm_70` SMEM/VRAM × 実装フック）

> ※ 既存台帳 `S1–S69`（`RoLaQ`, `FlagRot`, `AscMLA`, `OSCAR`, `OScaR`, `KVarN`, `YouZhi`, `AdaRoPE`, `GQLA` 等）との接続を保ちつつ、今回ライブ検索で全 arXiv/GitHub URL を一次検証した **38 手法** を網羅整理した。

| # | 手法名（年/会議） | 総合 Tier（内訳） | 対象メトリクス | 期待精度 / PPL / RULER 影響 | 1M ΔVRAM (vs B4 `7.88G`) | `sm_70` SMEM (`≤96KB`) & 速度 | `IKISUGI-phase0` 対象ファイル＆行番号 | 検証済み URL（arXiv / GitHub） |
|---:|---|---|---|---|---:|---|---|---|
| 1 | **1M FP64-mod2π RoPE & FP16 Scale Clamp 修正** | **`[L0]`** (バグ修正) | 1M 長文位相誤差 / NaN 防止 | 1M での `1.43°–7.16°` 位相ドリフト根絶・`0*Inf=NaN` 防止 | `±0.00 GiB` | SMEM `+0 B` / 速度影響 ~0% | `qsa27b_kernels.cuh:2876,2915,2996,3055,3179` 他計13箇所, `dfly2_drafter.cuh:176` | 実コード監査（独自発見） |
| 2 | **IQ4_NL / NF4 非線形 4-bit LUT on `c_kv`** (llama.cpp PR#5590 / QLoRA 2023) | **`[L0]`** + 軽微カーネル (`[L1]` LUT 校正可) | `c_kv` 4-bit 量子化誤差 (`recall` Top-1, Macro KL) | 回転済みガウス `c_kv` で Q4 MSE **30–50% 削減**（重み QErr 1.84%→1.10%）; `recall` の `-1.685pt` 相当分を大幅回復見込 | **`±0.00 GiB`** (同一 18 B/32) | **PASS** (`+0 B` SMEM via `__shfl_sync`, `kQsaIq4nlTable` 既存在) / 速度 ~同等 | `qsa27b_hmma.cuh:23-25`, `qsa27b_kernels.cuh:2985-3010,3115-3140,3302-3309,3415-3422,3609-3616,3973-3980,4411-4418,4605-4612`, `qsa27b_engine.cu:695,869` | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314) / [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) / [artidoro/qlora](https://github.com/artidoro/qlora) |
| 3 | **TurboQuant_mse (オフライン回転＋Lloyd-Max LUT)** (ICLR 2026 部分適用) | **`[L0]`** + 軽微カーネル | `c_kv` 4-bit 量子化 MSE | 既存 B4 Haar 回転との相乗で **Shannon 限界近傍の MSE 最小化**（4-bit 理論 SQNR 20.22 dB） | **`±0.00 GiB`** (blk32) / **`-0.34 GiB`** (per-vec norm) | **PASS** (`+0 B` SMEM via `__shfl_sync`) / 速度同等 | 同上（`IQ4_NL` と同一 LUT 経路、テーブルのみ Lloyd-Max 値へ差替） | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) |
| 4 | **ブロック 32 整列 $H_{32}$ ＋ 分散グルーピング (DuQuant / SKVQ / 静的 FlagRot)** (NeurIPS 2024 / 2024 / 2026) | **`[L1]`** (オフライン重み吸収、エンジン変更 0) | `c_kv` 32 要素ブロック間ダイナミックレンジ格差 | 全次元 Haar で静かな次元まで高分散に引きずられる現象を解消（FlagRot は Qwen3.8-27B 4-bit KL **13–89% 削減**実績） | **`±0.00 GiB`** | **PASS** (`+0 B` SMEM, **実行時コスト完全 0**, DFly2 透過) | **エンジン無改修**（`qsa-mla/scripts/transplant_mla_gguf.py:112-129` で `W_dkv, W_kb, W_vb` をオフライン変換） | [arXiv:2406.01721](https://arxiv.org/abs/2406.01721) ([Hsu1023/DuQuant](https://github.com/Hsu1023/DuQuant)) / [arXiv:2405.06219](https://arxiv.org/abs/2405.06219) ([cat538/SKVQ](https://github.com/cat538/SKVQ)) / [arXiv:2611.03992](https://arxiv.org/abs/2611.03992) |
| 5 | **Paley 非 2 冪 Hadamard ($H_{384} = H_{12} \otimes H_{32}$)** (2025) | **`[L0]`** (オフライン重み吸収) | `R=384` 非 2 冪次元の外れ値均等化 | B4 の密 Haar 回転と理論等価（既存 Haar 適用済みのため追加利得は微小、新規再初期化時の決定論的代替） | **`±0.00 GiB`** | **PASS** (オフライン吸収、コスト 0) | エンジン無改修（`transplant_mla_gguf.py`） | [arXiv:2504.13989](https://arxiv.org/abs/2504.13989) |
| 6 | **QuaRot** (NeurIPS 2024) | **`[L0]`** (`c_kv` 局所のみ; 全層は GDN 非互換) | 外れ値分散 (W4A4KV4) | LLaMA-2-7B W4A4KV4 PPL 5.48 (FP16 5.47)。**ただし B4 は既に Haar 回転済み**のため単体追加効果なし | **`±0.00 GiB`** | **PASS** (`c_kv` 局所のみ; GDN 48 層の残差ストリーム回転は不可) | エンジン無改修 | [arXiv:2404.00456](https://arxiv.org/abs/2404.00456) / [spcl/QuaRot](https://github.com/spcl/QuaRot) |
| 7 | **閉形式 Ridge 再校正 (`w_uk` / `w_uv` / `o_proj` Functional Reconstruction)** (SVD-LLM V2 / S23 応用) | **`[L1]`** (Zero-Backprop 最小二乗) | V 側支配残差（F15-5/F16-5）・`UD-Q4_K_M` 量子化ドリフト | 逆伝播ゼロで教師 Attention 出力 / `o_proj` 出力へのズレを直接修復（特に L27/L47/L35/L43 の V 誤差） | **`±0.00 GiB`** (`o_proj` Q8_0 化時は +0.10 GiB) | **PASS** (オフライン重み更新のみ、実行時コスト 0) | エンジン無改修（`transplant_mla_gguf.py` で Q8_0 移植） | [arXiv:2503.12340](https://arxiv.org/abs/2503.12340) / [AIoT-MLSys-Lab/SVD-LLM](https://github.com/AIoT-MLSys-Lab/SVD-LLM) |
| 8 | **KVTuner 型 層別混合精度 `c_kv` (`Q8_0` 選択層 + `IQ4_NL` 残層)** (2025) | **`[L1]`** + 軽微エンジン拡張 | 敏感層の `recall` Top-1 / KL 回復 | 最敏感 4 層（`L27, L47, L35, L43`）の `Q8_0` 化で Q4 劣化 (`-1.685 pt` recall) の過半を無学習回収 | **`+0.75 GiB`** (4層) / **`+3.00 GiB`** (全16層) | **PASS** (SMEM 不変、既に `KV_Q8` テンプレート実装済み) | `qsa27b_engine.cu:695,869,1368-1373,1502-1565,2144,2166,2633-2888` (`bool mla_kv_q8` を層別配列へ) | [arXiv:2502.04420](https://arxiv.org/abs/2502.04420) / [cmd2001/KVTuner](https://github.com/cmd2001/KVTuner) |
| 9 | **Q4_1 非対称量子化 (`20 B/32`: `d` + `m`)** | **`[L0]`** + 軽微カーネル | `c_kv` の非対称バイアス誤差 | 平均ゼロでないブロックの誤差低減（ただし Haar 回転後はほぼ対称なので `IQ4_NL` の方が高 ROI） | `+0.375 GiB` | **PASS** (`+0 B` SMEM, `fmaf(q,d,m)`) | `qsa27b_kernels.cuh:2985,3224,3609,3973`, `qsa27b_engine.cu:869` | GGML 標準仕様 |
| 10 | **静的 Outlier チャネル FP16 分離 (`k_out=32`, blk 0 のみ FP16)** | **`[L1]`** + 軽微カーネル | `c_kv` の上位 32 重要次元保護 | 分散上位 32 次元を先頭ブロックへ並べ替え（オフライン）＋ blk 0 を無劣化 FP16 保持 | **`+0.7188 GiB`** (`k_out=32`) | **PASS** (`+0 B` SMEM; `sh_c` が元々 FP16 のため読込も高速化) | `qsa27b_kernels.cuh:2985,3608,3972`, `qsa27b_engine.cu:869` | [arXiv:2401.18079](https://arxiv.org/abs/2401.18079) (KVQuant 静的変種) |
| 11 | **Sink トークン (`0..63`) + 直近窓 (`256`) FP16 保護** (KVQuant / RotateKV / SKVQ) | **`[L0]`** + 軽微〜中規模カーネル (`[L1]`/`[L2]`) | Attention Sink 破壊防止・長文安定性 | Sink の量子化歪みによる長文スコア崩壊を防止 | **`+0.0061 GiB`** (`6.25 MiB`!) | **PASS** (`+0 B` SMEM; 側方 FP16 バッファ参照分岐のみ) | `qsa27b_kernels.cuh:2966,3606,3970` + 6読込カーネル | [arXiv:2401.18079](https://arxiv.org/abs/2401.18079) / [arXiv:2501.16383](https://arxiv.org/abs/2501.16383) |
| 12 | **YaRN (`s=4`, 256K→1M) + Resonance RoPE + 統一 `mscale`** (ICLR 2024 / ACL 2024) | **`[L0]`** + 軽微カーネル | 256K→1M 外挿 PPL / NIAH / RULER | 学習ゼロで 256K 超の OOD 位相破綻を抑制。Resonance RoPE は整数波長丸めで TSTL ギャップ追加削減 | **`±0.00 GiB`** | **PASS** (`32` 要素 `__constant__` `inv_freq` + `scale` スカラーのみ) | 13 箇所の RoPE サイト (`qsa27b_kernels.cuh:2876,3055` 等) + `qsa27b_engine.cu:1501,1540-1565` | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) ([jquesnelle/yarn](https://github.com/jquesnelle/yarn)) / [arXiv:2403.00071](https://arxiv.org/abs/2403.00071) ([sheryc/resonance_rope](https://github.com/sheryc/resonance_rope)) |
| 13 | **LongRoPE / LongRoPE2 進化的周波数探索（探索部のみ）** (ICML 2024 / 2025) | **`[L1]`** (探索のみ; 混合学習は **`[L3]`**) | 32K–1M NIAH / RULER 外挿 | 32 本の RoPE 周波数係数 $\lambda_i$ を needle-driven PPL で最適化（LongRoPE は 8× 無学習拡張実証; LongRoPE2 フル学習版は 128K RULER 82.03 vs YaRN 49.39） | **`±0.00 GiB`** | **PASS** (YaRN と同一の `32` 要素 `inv_freq` テーブル) | 同上（`qsa27b_kernels.cuh` 13 箇所 RoPE サイト） | [arXiv:2402.13753](https://arxiv.org/abs/2402.13753) / [arXiv:2502.20082](https://arxiv.org/abs/2502.20082) / [microsoft/LongRoPE](https://github.com/microsoft/LongRoPE) |
| 14 | **Attention 温度校正 (`t * d^{-1/2}`) & Indexer 分離 `log_n` 校正** (Su 2021 / AdaRoPE S38) | **`[L0]`** / **`[L1]`** (エントロピー校正) | 256K–1M softmax 希釈（Indexer 側） vs 過先鋭化防止（QSA 本体） | QSA 本体（≤2,048 tok 固定）と Indexer（250K blk 膨張）を分離校正し長文検索リコール回復 | **`±0.00 GiB`** | **PASS** (`+0 B` SMEM; `k_mla_q_prep:2879-2886` で $Q$ 側へ乗算すれば全カーネル自動反映) | `qsa27b_kernels.cuh:2879-2886,2918-2925`, `qsa27b_engine.cu:1501,1540-1565` | Su (2021) / [arXiv:2607.19363](https://arxiv.org/abs/2607.19363) (S38) |
| 15 | **NTK-Aware / Dynamic NTK RoPE** (2023) | **`[L0]`** | 256K→1M 簡易外挿 | 実装最小だが高周波も僅かに伸び、`mscale` 不在のため YaRN に劣後 | **`±0.00 GiB`** | **PASS** (`rope_base` 変更のみ; `DFly2` 同期必須) | `qsa27b_engine.cu:298`, `dfly2_drafter.cuh:176` | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) 内定式化 |
| 16 | **SmoothQuant / AWQ / QServe SmoothAttention (`c_kv` 吸収版)** (ICML 2023 / MLSys 2024 / 2024) | **`[L1]`** (※`c_kv` への対角吸収は **非推奨**) | 重み量子化 (AWQ/imatrix) vs `c_kv` 外れ値 | **警告**: `attn_v_b.weight` の `Q8_0` ブロックが `R` 軸沿いのため、`c_kv` への非直交対角 $D$ 吸収は `W_vb` を破壊。FFN/GDN 重み再量子化時の AWQ/imatrix にのみ有効 | **`±0.00 GiB`** | **PASS** (ただし `c_kv` 対角吸収は精度悪化リスク高) | `transplant_mla_gguf.py:115,127` | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) / [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) / [arXiv:2405.04532](https://arxiv.org/abs/2405.04532) |
| 17 | **SVD-LLM / SVD-LLM V2 / Palu / ASVD / FWSVD** (2022–2025) | **`[L1]`** (初期化・層別ランク診断) | 層別ランク配分最適化・Step-0 初期化 | SVD-LLM V2 は LLaMA-30B 20% 圧縮 PPL 4.71 (ASVD 22.71)。Palu 50% 圧縮+3bit で PPL 5.77 (FP16 5.12)。B4 の `256/384/512` 配分再検証や B5 `uniform_512` 初期化に有用 | ランク配分次第（`uniform_512` は `+1.125 GiB`） | `R≤512` **PASS** / `R=640` **FAIL (`107.9 KB > 96 KB`)** | `qsa-mla/src/qsa_mla/svd_init.py`, `qsa27b_engine.cu:850`, `qsa27b_kernels.cuh:3783` | [arXiv:2403.07378](https://arxiv.org/abs/2403.07378) / [arXiv:2503.12340](https://arxiv.org/abs/2503.12340) / [arXiv:2407.21118](https://arxiv.org/abs/2407.21118) / [arXiv:2312.05821](https://arxiv.org/abs/2312.05821) / [arXiv:2207.00112](https://arxiv.org/abs/2207.00112) |
| 18 | **TransMLA / MHA2MLA / LatentLLM** (NeurIPS 2025 / ACL 2025 / 2025) | **`[L1]`** (初期化) / **`[L3]`** (蒸留) | GQA→MLA 変換・Balanced KV-PCA・RoRoPE/FreqFold | TransMLA 無学習 68.75% 圧縮で -1.65% 劣化。B4 は Balanced SVD 済。**残る未活用資産は RoRoPE / FreqFold による `k_rope` (現在 KV の 54% 占有) 圧縮** | `k_rope` 半減で **`-2.125 GiB`** 節約可能 | **PASS** (`k_rope` 次元削減は SMEM も削減) | `qsa27b_kernels.cuh:3052-3090`, `qsa27b_engine.cu:302` (`mla_rope_heads==n_head_kv` 制約解除要) | [arXiv:2502.07864](https://arxiv.org/abs/2502.07864) ([fxmeng/TransMLA](https://github.com/fxmeng/TransMLA)) / [arXiv:2502.14837](https://arxiv.org/abs/2502.14837) / [arXiv:2505.18413](https://arxiv.org/abs/2505.18413) |
| 19 | **HQQ** (2023/2024) | **`[L0]`** (データ不要高速重み量子化) | 重み量子化 (GGUF 代替) | 閉形式半二次最適化（$\ell_p$ 損失）で外れ値耐性高。ただし `IKISUGI` は GGUF `UD-Q4_K_M / Q8_0` 専用 | `±0.00 GiB` | GGML 形式変換が必要 (`[L2]`) | `qsa27b_hmma.cuh` | [mobiusml/hqq](https://github.com/mobiusml/hqq) |
| 20 | **TurboQuant フル版 (3.5-bit + QJL 1-bit 残差)** (ICLR 2026) | **`[L2: エンジン大改修]`** (手法は `[L0]`) | 3.5-bit での無劣化内積不偏推定 | Llama-3.1-8B LongBench **50.06** (FP16 50.06 完全一致), NIAH 0.997 (FP16 0.997) | `c_kv` 3.5b: **`-0.75 GiB`** (QJL 単独追加は **`+0.78 GiB`**) | **FAIL (SMEM)**: `S q_lat` の SMEM 常駐は `+24.6 KB > 4.67 KB` 残余。`sm_70` に 1-bit `bmma` なし・V 復元不可 | `qsa27b_engine.cu:869,1483`, `qsa27b_kernels.cuh:3650-3704,4014-4065` | [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) / [arXiv:2406.03482](https://arxiv.org/abs/2406.03482) ([amirzandieh/QJL](https://github.com/amirzandieh/QJL)) |
| 21 | **PolarQuant** (AISTATS 2026) | **`[L2: エンジン大改修]`** (手法は `[L0]`) | スケールレス 3.9-bit KV 圧縮 | Llama-3.1-8B LongBench **49.78** (FP16 50.06), NIAH 0.995 | 4-bit per-vec: `-0.34 GiB` / 3-bit: `-1.09 GiB` | **PASS (SMEM) / POOR (SFU)**: 毎タイル `4,096–8,192` 回の `sincosf` が `sm_70` SFU (16/SM) を直撃し大幅低速化 | `qsa27b_kernels.cuh:2966` + 全 6 読込カーネル | [arXiv:2502.02617](https://arxiv.org/abs/2502.02617) |
| 22 | **QJL (1-bit JL 残差単独)** (AAAI 2025) | **`[L2: エンジン大改修]`** (手法は `[L0]`) | Key 内積バイアス除去 | 1-bit 符号で不偏内積推定。**MLA の主残差は V 側（F15-5/F16-5: 75–85%）**のため Key 専門補正の ROI が低い | `+0.7813 GiB` (`c_kv`) / `+0.6250 GiB` (`k_rope`) | **FAIL (SMEM)** at `R=512`（グローバル staging 必須、V には非適用） | `qsa27b_engine.cu:869-874,1483`, `qsa27b_kernels.cuh:3650-3704` | [arXiv:2406.03482](https://arxiv.org/abs/2406.03482) / [amirzandieh/QJL](https://github.com/amirzandieh/QJL) |
| 23 | **GEAR (低ランク FP16 残差 + スパース外れ値)** (2024) | **`[L2: エンジン大改修]`** (手法は `[L0]`) | 量子化残差の低ランク補償 | 回転済み `c_kv` の量子化残差は白色雑音に近く低ランク構造が薄い | `+0.75 GiB` (`r_g=8` + 2% sparse) | **FAIL (SMEM)** (`r_g>=5` で `+5..16 KB > 4.67 KB` 残余)、可変長 CSR が CUDA Graph・固定ストライドを破壊 | `qsa27b_engine.cu:869`, `qsa27b_kernels.cuh:2966,3606,3970` | [arXiv:2403.05527](https://arxiv.org/abs/2403.05527) / [opengear-project/GEAR](https://github.com/opengear-project/GEAR) |
| 24 | **KIVI (Per-Channel K / Per-Token V)** (ICML 2024) | **`[L2: エンジン大改修]`** (手法は `[L0]`) | 2–3 bit 非対称 KV 量子化 | Llama-3.1-8B 3-bit LongBench 48.50, NIAH 0.981。MLA では K/V が単一 `c_kv` 融合済＋QSA `kQsaBlock=4` 散乱読込が系列軸量子化と構造衝突 | `-1.5 GiB` (2-bit 時) | **不適**：系列軸 32 トークン束ねが `kQsaBlock=4` ランダム収集と非互換 | 全 KV 構造再設計 | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) / [nanomaoli/KIVI](https://github.com/nanomaoli/KIVI) |
| 25 | **KVQuant フル版 (Dense-and-Sparse CSR + Pre-RoPE Per-Ch K)** (NeurIPS 2024) | **`[L2: エンジン大改修]`** (NUQ/Sink 要素のみ `[L1]` 抽出可) | 3-bit <0.1 PPL 劣化 | 動的 CSR スパース外れ値格納は QSA 疎ギャザーと SMEM で衝突。**NUQ LUT と Sink 保護だけ抽出採用が最適** | `+0.2–0.5 GiB` (1% sparse) | 動的 CSR は **POOR**（SMEM バンク競合・CUDA Graph 難） | `qsa27b_kernels.cuh:2966,3606,3970` | [arXiv:2401.18079](https://arxiv.org/abs/2401.18079) / [SqueezeAILab/KVQuant](https://github.com/SqueezeAILab/KVQuant) |
| 26 | **ZipCache / QAQ / AsymKV / MixKVQ** (2024–2025) | **`[L2: エンジン大改修]`** (`AsymKV` 層別配分のみ `[L1]`) | トークン別/クエリ別混合精度 | MixKVQ は Qwen-32B 推論 66.04% (BF16 67.84%)。ただしトークン毎可変ビット幅・K チャネル別分離は固定ストライド `c_kv` と衝突 | 構成依存 | 可変ストライドは `IKISUGI` ブロック管理を破壊 (`[L2]`) | KV アロケータ全体 | [arXiv:2405.14256](https://arxiv.org/abs/2405.14256) / [arXiv:2403.04643](https://arxiv.org/abs/2403.04643) / [arXiv:2410.13212](https://arxiv.org/abs/2410.13212) / [arXiv:2512.19206](https://arxiv.org/abs/2512.19206) |
| 27 | **Atom** (MLSys 2024) | **`[L2: エンジン大改修]`** (**V100 非適**) | W4A4 INT4-TC 高速化 | Ampere/Ada の INT4 TensorCore で 7.73× 高速化。**V100 `sm_70` には INT4-TC が物理的に不在** | — | **FAIL (HW 不在)** | — | [arXiv:2310.19102](https://arxiv.org/abs/2310.19102) / [efeslab/Atom](https://github.com/efeslab/Atom) |
| 28 | **QuIP# / QTIP / CQ / RVQ-KV / CommVQ / VQKV / TaSQ** (2024–2026) | **`[L2: エンジン大改修]`** (一部 `[L1]`/`[L3]`) | 1–2 bit 格子/トレリス/VQ 圧縮 | 1–2 bit 極限圧縮（TaSQ は 1-bit で 12.5–14×）。しかしオンライン最近傍探索/Viterbi 符号化コストが重く、4.5 bpw で既に 1M が V100 に収まる本構成では過剰圧縮 | `-2.0〜-2.6 GiB` | オンライン符号化・コードブック gather が `sm_70` で高コスト | 全 KV 書込/読込刷新 | [2402.04396](https://arxiv.org/abs/2402.04396) / [2406.11235](https://arxiv.org/abs/2406.11235) / [2405.03917](https://arxiv.org/abs/2405.03917) / [2410.15704](https://arxiv.org/abs/2410.15704) / [2506.18879](https://arxiv.org/abs/2506.18879) / [2603.16435](https://arxiv.org/abs/2603.16435) / [2610.03027](https://arxiv.org/abs/2610.03027) |
| 29 | **Dual Chunk Attention (DCA / ChunkLlama / Qwen2.5-1M)** (2024–2025) | **`[L2: エンジン大改修]`** (手法は `[L0]`) | 1M 学習不要外挿 | 3 種のチャンク相対位置分解で位置 OOD を遮断。ただし QSA の非連続 Top-512 ブロック収集と構造衝突 | `±0.00 GiB` | 3 系統 QK パスで Prefill/Decode カーネル全面改修要 | `k_qsa_mla_*` 全面 | [arXiv:2402.17463](https://arxiv.org/abs/2402.17463) ([HKUNLP/ChunkLlama](https://github.com/HKUNLP/ChunkLlama)) / [arXiv:2501.15383](https://arxiv.org/abs/2501.15383) |
| 30 | **Self-Extend / InfLLM / InfLLM-V2** (2024–2025) | **`[L2]`** / **`[L3]`** | 学習不要ブロック疎外挿 | 既に学習済み **QSA v2 Indexer** を搭載しており機能重複・劣後（Self-Extend の位置丸めは隣接ブロック衝突を誘発） | — | 非推奨（QSA v2 既存） | — | [2401.01325](https://arxiv.org/abs/2401.01325) / [2402.04617](https://arxiv.org/abs/2402.04617) / [2509.24663](https://arxiv.org/abs/2509.24663) |
| 31 | **SpinQuant (Cayley 学習回転) / FlatQuant / ButterflyQuant / OSTQuant / DartQuant** (2024–2025) | **`[L3: モデル大改修]`** (勾配最適化要) | 低ビット量子化向け最適化回転/アフィン | SpinQuant はランダム回転の分散を大幅低減; FlatQuant は LLaMA-3-8B W4A4 PPL 6.98 (vs SpinQuant 7.39)。ただし `c_kv` 局所限定でも勾配校正が必要（さらに FlatQuant の非直交アフィンは `W_vb` Q8_0 リスク有） | **`±0.00 GiB`** (直交版オフライン吸収時) | 直交版なら推論時 `+0 B` / コスト 0（学習環境は PyTorch 要） | オフライン重み移植 (`transplant_mla_gguf.py`) | [2405.16406](https://arxiv.org/abs/2405.16406) ([facebookresearch/SpinQuant](https://github.com/facebookresearch/SpinQuant)) / [2410.09426](https://arxiv.org/abs/2410.09426) ([ruikangliu/FlatQuant](https://github.com/ruikangliu/FlatQuant)) / [2509.09679](https://arxiv.org/abs/2509.09679) / [2501.13987](https://arxiv.org/abs/2501.13987) / [2511.04063](https://arxiv.org/abs/2511.04063) |
| 32 | **KVLinC** (2025) | **`[L3: モデル大改修]`** | 2-bit Key 線形誤差補正アダプタ | Qwen-3 / Llama-3.1 2-bit KV で高維持率だが、ランク 256 線形アダプタ学習必須 | 少量重み増 | 2-bit 前提・学習必須 | — | [arXiv:2510.05373](https://arxiv.org/abs/2510.05373) / [UtkarshSaxena1/kvlinc](https://github.com/UtkarshSaxena1/kvlinc) |
| 33 | **SSMax (Scalable-Softmax) / LongRoPE2 フル混合学習** (2025) | **`[L3: モデル大改修]`** | 長文 attention fading 根治 / 128K–1M RULER | SSMax は層別学習パラメータ $s$ による事前/継続学習前提。LongRoPE2 混合文脈学習（10B tok）は 128K RULER 82.03・短文 98.5% 維持 | `±0.00 GiB` | 推論時コストほぼ 0 だが再学習コスト大 | — | [arXiv:2501.19399](https://arxiv.org/abs/2501.19399) / [arXiv:2502.20082](https://arxiv.org/abs/2502.20082) |

---

## 3. Pillar 別 詳細技術分析と数理・コードベース検証

### Pillar 1: 回転・外れ値緩和（オフライン吸収の厳密代数と非 2 冪幾何）

#### 1.1 任意可逆変換 $M \in \mathrm{GL}(R)$ の `IKISUGI-phase0` 透過性証明
`transplant_mla_gguf.py:112-129` は GGUF へ以下を格納し、エンジンロード時（`qsa27b_engine.cu:552-580`）に `attn_k_b` から `w_uk_raw` を逆算復元する：
- `attn_kv_a_mqa.weight`: $W_{\text{dkv}} \in \mathbb{R}^{R \times 5120}$
- `attn_k_b.weight`: $W_{\text{kb},g} = (\mathrm{diag}(\gamma_{\text{nope}}) W_{\text{uk\_raw},g})^T \in \mathbb{R}^{R \times 192}$
- `attn_v_b.weight`: $W_{\text{vb},g} = W_{\text{uv},g} \in \mathbb{R}^{256 \times R}$
- エンジン起動時（`qsa27b_engine.cu:574-575`）：`h_uk_raw[g, d, c] = h_kb[g, c, d] / gamma_nope[d]`

ここで $c' = M c$ とする任意の可逆行列 $M$ をオフライン吸収する：
$$W_{\text{dkv}}' = M W_{\text{dkv}}, \qquad W_{\text{kb},g}' = M^{-T} W_{\text{kb},g}, \qquad W_{\text{vb},g}' = W_{\text{vb},g} M^{-1}$$
左からの $\mathrm{diag}(\gamma_{\text{nope}})$（次元 $d \in [0, 192)$）と右からの $M^{-1}$（次元 $c \in [0, R)$）は完全可換であるため：
1. **Exact KNorm（量子化前 `u_raw`, `qsa27b_engine.cu:1352-1358`）**：
   $$u_{\text{raw},g}' = W_{\text{uk\_raw},g}' c' = (W_{\text{uk\_raw},g} M^{-1})(M c) = u_{\text{raw},g} \implies \text{k\_inv\_rms は厳密不変}$$
2. **吸収スコア（`qsa27b_engine.cu:1485-1492`）**：$q_{\text{lat},h}'^T c' = (q_{\text{nope},h}^T W_{\text{uk\_gamma},g} M^{-1})(M c) = q_{\text{lat},h}^T c$
3. **Value 復元（`qsa27b_engine.cu:1574-1584`）**：$W_{\text{vb},g}' (\sum_j p_j c_j') = W_{\text{uv},g} M^{-1} M (\sum_j p_j c_j)$
4. **DFly2 / FoRE 完全透過性**：`dfly2_drafter.cuh:755-844, 958-1037` および `qsa27b_engine.cu:2136-2166` を直接検証した結果、DFly2 は `mla_c_kv` の基底を一切仮定せず、常にターゲット側の `w_kb_paired[i]` / `w_vb_paired[i]`（`L51/55/59`）を経由して吸収・復元する。また内蔵 MTP（`blk.64`）は独立の密 KV を持つため影響ゼロ。

#### 1.2 非直交変換（SmoothQuant / AWQ / FlatQuant）の致命的トラップ
- **`attn_v_b.weight` の `Q8_0` ブロック軸トラップ**：`attn_kv_a_mqa`（GGML `[5120, R]`）と `attn_k_b`（`[192, R, 4]`）は `Q8_0` の 32 要素ブロックが入力軸（`5120`, `192`）沿いだが、**`attn_v_b.weight`（GGML `[R, 256, 4]`）のみ `Q8_0` ブロックが潜在軸 `R` 沿い**である。
- そのため SmoothQuant 型の対角スケーリング $D$ や FlatQuant 型の非直交アフィン $P$（$\kappa(P) \gg 1$）を $c_{\text{kv}}$ に吸収すると、1 つの 32 要素ブロック内で $W_{\text{vb}} M^{-1}$ の列ノルムが大きくばらつき、単一 FP16 スケール $d_{\text{blk}}$ によって小スケール列が `Q8_0` で押し潰される。さらに `c_kv` 自体が 32 要素ブロック毎に `Q4_0` スケールを持つため、ブロック間スケーリングは冗長である。
- **結論**：`c_kv` にオフライン吸収して安全かつ有効なのは **直交行列 $Q$（$\kappa(Q)=1$, $\|W_{\text{vb}} Q^T\|_F = \|W_{\text{vb}}\|_F$）および置換行列 $P$** に限られる。
- また、GDN 48 層は非線形ゲート・1D Conv・再帰状態 $S_t$ を持つため、QuaRot / SpinQuant の残差ストリーム全体回転 $Q_{5120}$ は適用不可であり、**QSA 16 層の MLA 潜在空間 $R$ 内に閉じる設計**が唯一正しい。

#### 1.3 非 2 冪次元（`R=384`, `nope_dim=192`）と「全次元 Haar vs ブロック 32 分散グルーピング＋$H_{32}$」
- B4 は `train_phase1_local.py:522-526` で既に全次元 $R \times R$ QR Haar 直交回転を適用済みである。
- ここで重要な設計論点が浮上する：
  - **全次元 Haar / Paley $H_{384} = H_{12} \otimes H_{32}$**：全 $R$ 次元のエネルギーを全ブロックへ均等拡散するため、すべての 32 要素ブロックが同一の分散（最大特異値の影響を受けたグローバル RMS）を持つ。これは **`IQ4_NL` / `NF4`（均質ガウス仮定）との相性が抜群**である一方、「静かな低エネルギー部分空間」まで高エネルギー成分と同じ大きい `Q4_0` 量子化ステップ幅を背負わされる。
  - **DuQuant / SKVQ / 静的 FlagRot 型（`[L1]` キャリブレーション）**：まず既存 Haar 回転を戻した主軸空間（または校正データ上の `c_kv` 共分散固有空間 $C^T C = U \Lambda U^T$）において、分散（特異値）の近いチャネル同士を 32 本ずつバケット化する **分散ソート／Zigzag 置換 $P$** を行い、各 32 要素ブロック内のみ **$H_{32}$ または $I_{32}$（静的 FlagRot 選択、`[S30]`）** を適用する：$M = \mathrm{block\_diag}(B_0, \dots, B_{R/32-1})\, P\, U^T$（$B_b \in \{I_{32}, H_{32}\}$）。
  - 理論上、ブロック毎の分散 $\sigma_b^2$ に格差がある場合、水注ぎ（レート歪み）定理により **「分散バケット化＋ブロック内 $H_{32}$」の歪みは $\left(\prod_b \sigma_b^2\right)^{1/NB}$ に比例し、全次元 Haar の $\frac{1}{NB}\sum_b \sigma_b^2$ より AM-GM 不等式で厳密に小さい**（相加平均 ≥ 相乗平均）！しかも $M$ は完全直交（$\kappa(M)=1$）なので **`W_vb` の `Q8_0` 劣化もゼロ、エンジン変更ゼロ (`[L1]`)** で今すぐ A/B 比較可能である。

---

### Pillar 2: 2024–2026 KV 量子化・誤差補償（なぜ `IQ4_NL` + 選択的 `Q8_0` が `sm_70` でパレート最適か）

#### 2.1 `Q4_0` → `IQ4_NL` / `TurboQuant_mse` 4-bit LUT の数理的優位性
- 現在の B4 は Haar 回転済みのため、各 32 要素ブロック内の要素は $\mathcal{N}(0, \sigma^2)$ に近い。
- 32 標本からの `absmax` 均一量子化 `Q4_0`（`d = mx / -8.0f`）は、32 標本の最大値期待値 $\mathbb{E}[\max_{1..32}|Z_i|] \approx 2.38\sigma$（裾では $3.5\sigma$）に引っ張られて中央部の分解能が粗くなり、理論 MSE が約 `0.015–0.020`（SQNR ~17–18 dB）に留まる。
- これに対し、同一 **18 B / 32 要素（`+0.00 GiB` @ 1M）** の **`IQ4_NL`**（`kQsaIq4nlTable = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}`）またはガウス最適 16 値 **Lloyd-Max (`NF4` / `TurboQuant_mse` Stage 1)** へ切り替えると、理論 MSE は **`~0.0095`（SQNR 20.22 dB）** へ低下し、**量子化誤差が約 30–50% 削減**される（`llama.cpp` PR #5590 の実測でも LLaMA-2-7B QErr `1.84% → 1.10%`）。
- **`sm_70` 実装コストの極小性**：
  - `qsa27b_hmma.cuh:23-25` に `kQsaIq4nlTable[16]` が既に存在。
  - デコード側（`k_qsa_mla_sparse_flash_wmma:3609-3616`, `k_qsa_mla_decode_splitk_wmma:3973-3980` 等 6 カーネル）では、コンスタントメモリへのランダムアクセス直列化を避けるため、プロローグで各レーン `lane < 16` が `float lut_v = (float)kQsaIq4nlTable[lane] / 127.0f;` をレジスタ 1 本に保持し、アンパック時に **`__shfl_sync(0xffffffffu, lut_v, q)`** で引く。**SMEM 増加 `+0 B`、レジスタ増 `+1 本`（スピル 0 維持）、VRAM 増 `+0.00 GiB`**。
  - 書込側（`k_mla_kv_write:2985-3010`, `_tree:3115-3140`）は 15 個の境界値に対する 4 段二分探索（分岐なし `int q = 0; q += (x_norm >= mid7) ? 8 : 0; ...`）で 4 サイクル以内に確定。さらに `[L1]` 拡張として、`c_kv` 実測分布から層共通/層別の 16 値 k-means（KVQuant NUQ）を校正しても同一カーネルで動く。

#### 2.2 2025–2026 最先端 KV 手法（TurboQuant / PolarQuant / QJL / GEAR / KIVI / VQ-KV）の `sm_70` 敵対的査定
1. **TurboQuant フル版 (`arXiv:2504.19874`, ICLR 2026) & QJL (`arXiv:2406.03482`, AAAI 2025)**：
   - アルゴリズム自体は `[L0]`（データ非依存）で Llama-3.1-8B LongBench 3.5-bit `50.06`（FP16 完全一致）と驚異的だが、**V100 `sm_70` かつ MLA `c_kv` では 3 重の障壁**がある：
     1. **SMEM 超過**：QJL の射影クエリ $S q_{\text{lat}}$（`24 × 512 × 2 B = 24,576 B`）は `R=512` の残余 SMEM `4,672 B` に全く入らない（グローバルステージングで HBM 帯域消費増）。
     2. **HW 命令不在**：`sm_70` に 1-bit `bmma` がなく、32-bit `popcount` の SIMT ループが `HMMA.884` の 8–16 倍遅い。
     3. **MLA 誤差構造との不一致**：F15-5 / F16-5 で実証された通り、**B4 MLA 残差の 75–85% は Value 側**であり、Key 内積不偏推定専用の QJL は主因（V 復元）を改善できない。
   - **採るべき果実**：TurboQuant の **Stage 1（直交回転＋最適 Lloyd-Max スカラーコードブック）だけを `IQ4_NL` / `NF4` 形式で抽出採用**すれば、`[L0/L1]`・SMEM `+0 B`・VRAM `+0.00 GiB` で最大利益を得られる。
2. **PolarQuant (`arXiv:2502.02617`, AISTATS 2026)**：
   - 毎 KV タイル読込時にペア毎の `sincosf` が `4,096–8,192` 回発生。V100 の SFU は 16 基/SM（FP32 の 1/4）かつ HMMA との並列投入が詰まるため、デコード速度が深刻に低下する（`[L2]` かつ V100 非推奨）。
3. **GEAR (`arXiv:2403.05527`) & KVQuant Dense-and-Sparse (`arXiv:2401.18079`)**：
   - `GEAR` は `r_g >= 5` の低ランク基底 $U_g$（`R × r_g × 2 B`）だけで SMEM 残余 `4,672 B` を超過。しかも Haar 回転済み `c_kv` の量子化残差は低ランク相関が消滅しているため補償効率が低い。可変長 CSR スパース外れ値も固定ストライド `ROW_BYTES` と CUDA Graph を破壊する（`[L2]` 非推奨）。
   - 一方、**静的 Outlier FP16 分離**（分散上位 32 次元を先頭ブロックへオフライン置換し、`b == 0` のみ FP16 直読）および **Sink (`0..63`) + Recent (`256`) FP16 保護**（わずか `6.25 MiB` @ 1M）は SMEM `+0 B` で `sm_70` に綺麗に収まる。
4. **KIVI (`arXiv:2402.02750`) / ZipCache (`2405.14256`) / MixKVQ (`2512.19206`) / VQ-KV 群 (`CommVQ`, `VQKV`, `TaSQ`)**：
   - `KIVI` の系列軸 per-channel K 量子化は QSA の `kQsaBlock=4` ランダム収集と非互換。`ZipCache` / `QAQ` のトークン別可変ビット幅は固定ストライドを破壊。`Atom` は `sm_70` に INT4-TC 不在。1–2 bit VQ 系は 4.5 bpw で 1M が既に収まる本構成では符号化コスト過大。
5. **KVTuner 型 層別混合精度 (`arXiv:2502.04420`)**：
   - 既存カーネルは既に `KV_Q8` テンプレートを完全実装しており、ホスト側 `bool mla_kv_q8`（`qsa27b_engine.cu:695`）を層別配列 `std::vector<bool>` へ拡張するだけで即時稼働する（`[L1]` + 軽微変更）。

---

### Pillar 3: MLA 潜在空間・ランク回復（Zero-Backprop 閉形式校正と層別配分）

1. **SVD-LLM V2 (`arXiv:2503.12340`) & Palu (`arXiv:2407.21118`) の `[L1]` 活用**：
   - 従来の ASVD（対角スケーリング）はチャネル間相関 $X^T X$ を見落とすため高圧縮で崩壊するが、Cholesky 白色化（$X^T X + \lambda I = S S^T$）上での SVD は切断誤差 $\|W X - \hat{W} X\|_F^2 = \sum_{i>r} \sigma_i^2$ を厳密表現する。
   - **既存 B4 モデルに対する Zero-Backprop 閉形式 Ridge 再校正 (`[L1]`)**：
     - B4 の封印 test 残差は **V 側が K 側の 2〜3.5 倍支配的**（F15-5/F16-5）。
     - 校正データ（`mla_v4/train` 等 50–100 文書）の順伝播で、実際に `Q4_0`（または `IQ4_NL`）量子化＋デクォンタイズを経た潜在キャッシュ $\hat{C}_{\text{KV}}$ および Attention 出力 $U_{\text{lat}} = \sum_j p_j \hat{c}_j$ を収集し、教師 FP16 の $V_{\text{teacher}}$ または `o_proj` 出力 $Y_{\text{teacher}}$ に対し、**勾配降下ゼロの閉形式 Ridge 回帰**で $W_{\text{uv}}$ と $W_O$ を更新できる：
       $$W_{\text{uv},g}^* = \left(V_{\text{teacher},g} \hat{C}^T\right)\left(\hat{C} \hat{C}^T + \lambda I\right)^{-1}, \qquad W_O^* = \left(Y_{\text{teacher}} Z_{\text{gated}}^T\right)\left(Z_{\text{gated}} Z_{\text{gated}}^T + \lambda I\right)^{-1}$$
     - これは S23（Functional Reconstruction）および SVD-LLM V2 の「2-step loss-optimized update」の Zero-Backprop 版であり、`UD-Q4_K_M` 量子化誤差や `IQ4_NL` 変更後の微細ドリフトを数分で吸収し、`Q8_0` テンソルとして GGUF へ無劣化移植できる。
2. **層別ランク配分と `sm_70` の壁**：
   - `uniform_512`（`9.00 GiB` @ 1M, `+1.125 GiB`）は SMEM (`93,632 B <= 98,304 B`)・VRAM（FoRE 残 `+2.11 GiB`）ともに **PASS** だが、モデル再変換/蒸留を要するため **`[L3]`**（または初期化のみ `[L1]`）。
   - `R = 640` は **`107,968 B > 98,304 B`** で `sm_70` 現行 WMMA カーネルに収まらず **`[L2]` + `[L3]`** の二重コストとなるため棄却。
3. **`k_rope`（現在 1M KV の 54.0% = `4.25 GiB` を占有）の圧縮余地**：
   - `TransMLA`（RoRoPE / FreqFold）および `YouZhi` (`S37`) による `dr=4 → dr=1/2` 圧縮は `2.125–3.19 GiB` の巨大 VRAM 解放をもたらすが、`qsa27b_engine.cu:302-304` の `mla_rope_heads == n_head_kv` 制約解除と蒸留 (`[L3]`) が必要。一方、**`k_rope` の `Q8_0 → IQ4_NL` 化**なら **`-2.00 GiB`** を `[L1]` 検証で即試せる（PROPOSAL V5 の Track 3' に直結）。

---

### Pillar 4: 32K–1M における RoPE / 温度 / Attention Scaling & Exact KNorm 数値監査

#### 4.1 1M 実行前に必須の `[L0]` 数値バグ修正 3 点（実コード監査発見）
1. **FP32 RoPE 位相量子化バグ（13 箇所のカーネル）**：
   - `k_mla_q_prep:2876`, `k_mla_q_prep_tree:2915`, `k_mla_kv_write:3055`, `k_mla_kv_write_tree:3179`, QSA Indexer 5 箇所（`:952, 981, 1006, 1485, 1512`）, GQA (`:896`), DFly2 (`:1950, 1984`), MTP (`:2417`)。
   - `pos = 1,048,575`（`base = 1e7`, `n_rot = 64`）では $\theta_0 = 1,048,575.0\text{f}$・$\theta_1 = 633,650.0625\text{f}$ となり、FP32 ULP が **`0.0625–0.125 rad`（`3.58°–7.16°`）**、$p=1$ で FP64 真値から **`0.0249 rad`（`1.43°`）の位相誤差**を生む。YaRN/LongRoPE の非整数スケールを掛けると $p=0$ でも `0.125 rad` 階段状の位相跳びが発生する。
   - **修正（`[L0]`）**：`double theta = fmod((double)pos * inv_freq_64[p], 2.0 * 3.14159265358979323846); sincosf((float)theta, &sn, &cs);`（`q_prep` / `kv_write` は $O(T)$ のためスループット影響ゼロ）。
2. **`DFly2Runtime::rope_base` 未同期バグ**：
   - `qsa27b_engine.cu:298` は GGUF から `model.rope_base` を読むが、`dfly2_drafter.cuh:176` は `1e7f` をハードコード。YaRN 等で `rope_base` / `inv_freq` を変えると DFly2 とターゲットの RoPE が乖離し受理長 $\tau$ が激落する。必ず `model` から同期すること。
3. **FP16 スケール飽和による `(8-8)*Inf = NaN` ハザード & `sparse_flash_wmma` `m_old` ガード**：
   - `k_mla_kv_write:2996,3016,3073,3085` および `mtp_write_kv_vec:2351,2373` で `__float2half(...)` 前に `fminf(fmaxf(..., -65504.0f), 65504.0f)` を入れること。また `k_qsa_mla_sparse_flash_wmma:3712` に `decode_splitk_wmma:4073` と同等の `(m_old > -1e29f)` ガードを追加すること。
   - なお `k_inv_rms`（`rsqrtf(ss / 256.0f + eps)`, `eps = 1e-6f`）自体は $(0, 1000]$ に厳密有界かつ FP32 保持のため数値的に安全。

#### 4.2 256K → 1M ($s=4$) 外挿の Tier 分類と QSA × Exact KNorm 固有の設計原則
- **YaRN (`[L0]`) + Resonance RoPE (`[L0]`)**：
  - `Qwen3.8-27B` はネイティブ 256K（`rope_base=1e7`）→ 1M で $s=4$。32 ペア（`rope_dim=64`）の `inv_freq_64[32]` を `__constant__ double c_rope_inv_freq[32]` に格納し、YaRN の NTK-by-parts ランプ（$\alpha=1, \beta=32$）＋ Resonance RoPE の整数波長丸め（$\tilde{\lambda}_i = \mathrm{round}(\lambda_i)$ for $\lambda_i < 256\text{K}$）を適用すれば **学習ゼロ (`[L0]`)** で 13 箇所すべてを一括制御可能。
- **LongRoPE2 流 進化的探索 (`[L1]`)**：
  - 32 個のスカラー因子 $\lambda_0..\lambda_{31}$ の探索空間は非常に小さく、128K–1M の needle-driven 検証文脈での順伝播 PPL を目的関数とした進化的探索（勾配なし）が現実的。
- **Attention 温度 (`mscale` / `log_n`) の厳密な適用位置**：
  - **禁止**：`mscale` を `q_rope` / `k_rope`（64 次元）だけに掛けると、`c_kv`（192 次元）に対する位置スコア比が $1.2965\times$ に歪み、かつ `Exact KNorm` 計算前に掛けると `k_inv_rms` で相殺される。
  - **正解**：
    1. 固定温度 $t$（YaRN `mscale^2` や層別校正温度）は `qsa27b_engine.cu:1501, 1540-1565` の `scale` へ適用（`[L0/L1]`）。
    2. 位置依存スケーリング（必要な場合）は **`k_mla_q_prep:2879-2886` および `_tree:2918-2925` で `q_rope` と `q_nope_f16` の双方に同一係数**を掛ければ、Dense TC / Sparse Flash / Split-K / Scalar の全 MLA カーネルに自動伝播する（注意スコアは $Q$ に対し線形のため）。
    3. **QSA 本体と Indexer の温度分離**：QSA 本体は 1M でも Top-512 ブロック（≤ 2,048 トークン）固定のため `log_n(pos)` をそのまま掛けると過先鋭化する。まず **Indexer の長文スコア希釈**（250K ブロック走査）に対して温度・YaRN 整合を優先校正し、本体側は `[L1]` で 32K/128K/1M NIAH 検証による緩やかな温度 $t \in [1.0, 1.15]$ に留めるべきである。

---

## 4. Volta V100 (`sm_70`) SMEM & 1M VRAM 厳密監査台帳

### 4.1 `mla_flash_wmma_smem_bytes<R>()` 監査（ハード上限 = `98,304 B`）
$$\text{SMEM}(R) = 112 R + 36,288\text{ B} \qquad (\text{制約: } R \bmod 64 = 0,\; \text{NV} = R/64)$$

| ランク $R$ | 必要 SMEM | 上限 `98,304 B` 対残余 | 構造制約 | `sm_70` 判定 |
|---:|---:|---:|---|---|
| `256` | `64,960 B` | `+33,344 B` | `NV=4, NB=8`（実装済） | **PASS** |
| `384` | `79,296 B` | `+19,008 B` | `NV=6, NB=12`（実装済） | **PASS** |
| `448` | `86,464 B` | `+11,840 B` | `NV=7, NB=14`（dispatch 追加のみ） | **PASS** |
| **`512`** | **`93,632 B`** | **`+4,672 B`** | `NV=8, NB=16`（実装済） | **PASS（無改修上限）** |
| `544` | `97,216 B` | `+1,088 B` | `R % 64 != 0` で `NV` 破綻 | **FAIL** |
| `576` | `100,800 B` | **`-2,496 B`** | 96 KB 超過 | **FAIL (`[L2]` K-tiling 必須)** |
| `640` | `107,968 B` | **`-9,664 B`** | 96 KB 超過 | **FAIL (`[L2]` K-tiling 必須)** |

### 4.2 1M (`1,048,576` tok) VRAM 収支台帳（基準: B4 `7.8750 GiB`, FoRE 空き `3.23 GiB`, DFly2 空き `5.72 GiB`）
※ `1,048,576 / 2^30 = 1 / 1024` より、全 16 層合計 **`X B/tok` = `(X / 1024) GiB` @ 1M**。

| 構成案（16 QSA 層 @ 1M） | B/tok (16L) | 総 MLA KV | ΔVRAM vs B4 | FoRE 残余 (`3.23G` 基準) | DFly2 残余 (`5.72G` 基準) | 判定 |
|---|---:|---:|---:|---:|---:|---|
| **B4 基準** (`c_kv Q4_0` + `kr Q8_0` + `ir F32`) | `8,064 B` | `7.8750 GiB` | `±0.0000 GiB` | `+3.23 GiB` | `+5.72 GiB` | **PASS** |
| **`c_kv` `Q4_0 → IQ4_NL / NF4 / TurboQuant_mse LUT`** | `8,064 B` | `7.8750 GiB` | **`±0.0000 GiB`** | **`+3.23 GiB`** | **`+5.72 GiB`** | **PASS（最優先）** |
| **オフライン直交回転 ($H_{32}$+分散置換 / 静的 FlagRot) + Ridge 校正** | `8,064 B` | `7.8750 GiB` | **`±0.0000 GiB`** | **`+3.23 GiB`** | **`+5.72 GiB`** | **PASS（最優先）** |
| **Sink (`64`) + Recent (`256`) FP16 保護** | `—` (`+6.25 MiB`) | `7.8811 GiB` | **`+0.0061 GiB`** | `+3.22 GiB` | `+5.71 GiB` | **PASS** |
| **`c_kv` `Q4_0 → Q4_1`** (`20 B/32`) | `8,448 B` | `8.2500 GiB` | `+0.3750 GiB` | `+2.86 GiB` | `+5.35 GiB` | **PASS** |
| **静的 Outlier FP16 (`k_out=32`, blk 0 FP16)** | `8,800 B` | `8.5938 GiB` | `+0.7188 GiB` | `+2.51 GiB` | `+5.00 GiB` | **PASS** |
| **KVTuner 選択的 `Q8_0` 最敏感 4 層** (`L27:256, L47:384, L35:512, L43:384`) | `8,832 B` | `8.6250 GiB` | **`+0.7500 GiB`** | **`+2.48 GiB`** | **`+4.97 GiB`** | **PASS（高推奨）** |
| **KVTuner 選択的 `Q8_0` 1 層単価** (`r256` / `r384` / `r512`) | — | — | `+0.125 / +0.188 / +0.250 GiB` | `>= +2.98 GiB` | `>= +5.47 GiB` | **PASS** |
| **全 16 層 `c_kv Q8_0`** | `11,136 B` | `10.8750 GiB` | `+3.0000 GiB` | **`+0.23 GiB` (危険)** | **`+2.72 GiB`** | **PASS (DFly2) / TIGHT (FoRE)** |
| **均一 `R=512`** (`Q4_0` + `kr Q8_0` + `ir`) | `9,216 B` | `9.0000 GiB` | `+1.1250 GiB` | `+2.11 GiB` | `+4.60 GiB` | **PASS** (`[L3]` モデル変更要) |
| **`k_rope` `Q8_0 → IQ4_NL/Q4_0`**（`c_kv` B4 維持） | `6,016 B` | `5.8750 GiB` | **`-2.0000 GiB`** | **`+5.23 GiB`** | **`+7.72 GiB`** | **PASS** (大幅 VRAM 解放) |
| **`k_rope` `Q8_0 → FP16`**（`c_kv` B4 維持） | `11,904 B` | `11.6250 GiB` | `+3.7500 GiB` | **`-0.52 GiB` (OOM)** | `+1.97 GiB` | **FAIL (FoRE)** |
| **QJL 1-bit 残差 on `c_kv`** | `8,864 B` | `8.6563 GiB` | `+0.7813 GiB` | `+2.45 GiB` | `+4.94 GiB` | **FAIL (SMEM)** |
| **GEAR (`r_g=8` + 2% sparse) on `c_kv`** | `8,832 B` | `8.6250 GiB` | `+0.7500 GiB` | `+2.48 GiB` | `+4.97 GiB` | **FAIL (SMEM)** |
| **均一 `R=640`** (`Q4_0` + `kr Q8_0` + `ir`) | `10,368 B` | `10.1250 GiB` | `+2.2500 GiB` | `+0.98 GiB` | `+3.47 GiB` | **FAIL (SMEM `107.9 KB`)** |

---

## 5. 実装優先度ロードマップ（推奨アクション順序）

### Priority 1：即時着手の `[L0]` / `[L1]` ゼロ再学習セット（期待 ROI 最高・リスク最小）
1. **1M 数値健全化パッチ (`[L0]`)**:
   - 全 13 RoPE サイトの `double` + `fmod(..., 2π)` 化、`DFly2Runtime::rope_base` 同期、`k_mla_kv_write` の `±65504.0f` クランプ、`k_qsa_mla_sparse_flash_wmma:3712` の `m_old` ガード。
2. **`c_kv` 量子化の `Q4_0 → IQ4_NL`（およびガウス Lloyd-Max 16 値 LUT）A/B 検証 (`[L0/L1]` + 軽微カーネル)**:
   - まず Python fake-quant で `B4`（既存 Haar 回転済み）に対し `IQ4_NL` と 16 値 Lloyd-Max LUT の `dev100` / `recall` 改善幅を測定（数分）。
   - 有意改善を確認次第、`kQsaIq4nlTable` + `__shfl_sync` で 2 書込＋6 読込カーネルへ実装（**VRAM `+0.00 GiB`・SMEM `+0 B`**）。
3. **オフライン直交再基底化（分散グルーピング＋ブロック 32 $H_{32}$ / 静的 FlagRot）＋ 閉形式 Ridge 校正 (`[L1]`, エンジン無改修)**:
   - 現行 B4 の全次元 Haar 回転に対し、「主軸空間での分散バケット化＋ブロック内 $H_{32}$ / 静的 FlagRot」と「実パック `IQ4_NL`/`Q4_0` 量子化後の `w_uv / o_proj` 閉形式 Ridge 再フィット」を `mla_v4/dev` 上で A/B 評価。完全直交のため `W_vb` Q8_0・`Exact KNorm`・`DFly2` すべて無傷で GGUF 差替え可能。
4. **YaRN + Resonance RoPE + QSA/Indexer 分離温度校正 (`[L0/L1]`)**:
   - 32 要素 `__constant__ double c_rope_inv_freq[32]` を導入し、32K / 128K / 256K / 1M の plain-decode NIAH で「YaRN (`s=4`, 統一 `mscale^2`)」「+ Resonance RoPE」「+ LongRoPE2 型 `[L1]` 進化的探索」「+ Indexer 分離温度」を比較。

### Priority 2：VRAM 余力を活かす高確実 `[L1]` 拡張
5. **KVTuner 型 層別選択的 `Q8_0` (`[L1]` + 軽微エンジン拡張)**:
   - `qsa27b_engine.cu:695` の `mla_kv_q8` を 16 層配列化。G0 の 1 層入替診断で最敏感 4 層（候補 `L27, L47, L35, L43`）を特定し、`+0.75 GiB` @ 1M（FoRE 残 `+2.48 GiB`）で `recall` Top-1 劣化を直接回収。
   - **さらに併用オプション**：`k_rope` を `IQ4_NL` 化（`-2.00 GiB`）して品質劣化が許容内なら、浮いた `2.00 GiB` で全 16 層中 10–12 層の `c_kv` を `Q8_0` 化しても FoRE 共存可能。
6. **Sink (`0..63`) + Recent (`256`) FP16 保護 (`[L0]` + 軽微〜中規模カーネル)**:
   - `+6.25 MiB` @ 1M で長文 128K–1M の Attention Sink 精度を保護。

### Priority 3：明確な棄却・保留判定（Volta `sm_70` 制約による線引き）
- **棄却 (`sm_70` 不適)**: `Atom`（INT4-TC 不在）、`PolarQuant`（SFU 律速）、`QJL`（SMEM 超過＋V 側非対応＋1-bit `bmma` 不在）、`GEAR`（SMEM 超過＋可変 CSR）、`KIVI`（per-channel K と QSA ブロック収集の衝突）、`SmoothQuant / FlatQuant` の `c_kv` 対角/非直交吸収（`W_vb` の `Q8_0` 破壊）、`Self-Extend / InfLLM`（QSA v2 と機能重複）。
- **将来 `[L2]`/`[L3]` 枠へ保留**: `R=640`（SMEM K-tiling 大改修要）、`DCA`（QSA 疎収集との統合改修要）、`SpinQuant` / `ButterflyQuant` / `LongRoPE2` 混合文脈学習 / `SSMax`（バックプロップ必須）、`YouZhi` / `TransMLA` FreqFold による `dr=4 → dr=1/2` 再蒸留（B5 以降の `[L3]` トラック）。

---

## 6. 検証済み一次文献・OSS 台帳（既存 `S1–S69` 補完・全 URL ライブ確認済）

- **Pillar 1 (Rotations & Scaling)**:
  - QuaRot (NeurIPS 2024): https://arxiv.org/abs/2404.00456 | https://github.com/spcl/QuaRot
  - SpinQuant (ICLR 2025): https://arxiv.org/abs/2405.16406 | https://github.com/facebookresearch/SpinQuant
  - FlatQuant (ICML 2025): https://arxiv.org/abs/2410.09426 | https://github.com/ruikangliu/FlatQuant
  - DuQuant (NeurIPS 2024 Oral): https://arxiv.org/abs/2406.01721 | https://github.com/Hsu1023/DuQuant
  - SmoothQuant (ICML 2023): https://arxiv.org/abs/2211.10438 | https://github.com/mit-han-lab/smoothquant
  - AWQ (MLSys 2024): https://arxiv.org/abs/2306.00978 | https://github.com/mit-han-lab/llm-awq
  - QServe / SmoothAttention (2024): https://arxiv.org/abs/2405.04532 | https://github.com/mit-han-lab/qserve
  - RotateKV (IJCAI 2025): https://arxiv.org/abs/2501.16383
  - Gradual Binary Search & Paley Dimension Expansion (2025): https://arxiv.org/abs/2504.13989
  - OSTQuant (2025): https://arxiv.org/abs/2501.13987
  - ButterflyQuant (2025): https://arxiv.org/abs/2509.09679
  - KVLinC (2025): https://arxiv.org/abs/2510.05373 | https://github.com/UtkarshSaxena1/kvlinc
  - DartQuant (NeurIPS 2025): https://arxiv.org/abs/2511.04063 | https://github.com/CAS-CLab/DartQuant
- **Pillar 2 (KV Quantization & Codebooks)**:
  - KIVI (ICML 2024): https://arxiv.org/abs/2402.02750 | https://github.com/nanomaoli/KIVI
  - KVQuant (NeurIPS 2024): https://arxiv.org/abs/2401.18079 | https://github.com/SqueezeAILab/KVQuant
  - GEAR (2024): https://arxiv.org/abs/2403.05527 | https://github.com/opengear-project/GEAR
  - QJL (AAAI 2025): https://arxiv.org/abs/2406.03482 | https://github.com/amirzandieh/QJL
  - PolarQuant (AISTATS 2026): https://arxiv.org/abs/2502.02617
  - TurboQuant (ICLR 2026): https://arxiv.org/abs/2504.19874
  - SKVQ (2024): https://arxiv.org/abs/2405.06219 | https://github.com/cat538/SKVQ
  - ZipCache (NeurIPS 2024): https://arxiv.org/abs/2405.14256 | https://github.com/ModelTC/ZipCache
  - Atom (MLSys 2024): https://arxiv.org/abs/2310.19102 | https://github.com/efeslab/Atom
  - QAQ (2024): https://arxiv.org/abs/2403.04643 | https://github.com/ClubieDong/QAQ-KVCacheQuantization
  - AsymKV (2024/2025): https://arxiv.org/abs/2410.13212 | https://github.com/the-scale-lab/Asymkv
  - KVTuner (2025): https://arxiv.org/abs/2502.04420 | https://github.com/cmd2001/KVTuner
  - MixKVQ (2025): https://arxiv.org/abs/2512.19206 | https://github.com/ZeroNLP/MixKVQ
  - QLoRA / NF4 (NeurIPS 2023): https://arxiv.org/abs/2305.14314 | https://github.com/artidoro/qlora
  - IQ4_NL (GGML / llama.cpp): https://github.com/ggml-org/llama.cpp
  - HQQ (2023/2024): https://github.com/mobiusml/hqq
  - QuIP# (2024): https://arxiv.org/abs/2402.04396 | https://github.com/Cornell-RelaxML/quip-sharp
  - QTIP (2024): https://arxiv.org/abs/2406.11235 | https://github.com/Cornell-RelaxML/qtip
  - Coupled Quantization / CQ (2024): https://arxiv.org/abs/2405.03917
  - RVQ-KV (2024): https://arxiv.org/abs/2410.15704 | https://github.com/iankur/vqllm
  - CommVQ (ICML 2025): https://arxiv.org/abs/2506.18879 | https://github.com/UMass-Embodied-AGI/CommVQ
  - VQKV (2026): https://arxiv.org/abs/2603.16435 | https://github.com/LUMIA-Group/VQKV
  - TaSQ (2026): https://arxiv.org/abs/2610.03027 | https://github.com/mscheong01/tasq
- **Pillar 3 (MLA Latent & SVD Recovery)**:
  - FWSVD (2022): https://arxiv.org/abs/2207.00112
  - ASVD (2023): https://arxiv.org/abs/2312.05821 | https://github.com/hahnyuan/ASVD4LLM
  - SVD-LLM (ICLR 2025): https://arxiv.org/abs/2403.07378 | https://github.com/AIoT-MLSys-Lab/SVD-LLM
  - SVD-LLM V2 (NAACL 2025): https://arxiv.org/abs/2503.12340 | https://github.com/AIoT-MLSys-Lab/SVD-LLM
  - Palu (ICLR 2025): https://arxiv.org/abs/2407.21118 | https://github.com/shadowpa0327/Palu
  - TransMLA (NeurIPS 2025): https://arxiv.org/abs/2502.07864 | https://github.com/fxmeng/TransMLA
  - MHA2MLA (ACL 2025): https://arxiv.org/abs/2502.14837 | https://github.com/JT-Ushio/MLAfication
  - LatentLLM (2025): https://arxiv.org/abs/2505.18413
- **Pillar 4 (RoPE & Long-Context Scaling)**:
  - YaRN (ICLR 2024): https://arxiv.org/abs/2309.00071 | https://github.com/jquesnelle/yarn
  - Resonance RoPE (ACL 2024): https://arxiv.org/abs/2403.00071 | https://github.com/sheryc/resonance_rope
  - LongRoPE (ICML 2024): https://arxiv.org/abs/2402.13753 | https://github.com/microsoft/LongRoPE
  - LongRoPE2 (2025): https://arxiv.org/abs/2502.20082 | https://github.com/microsoft/LongRoPE
  - Scalable-Softmax / SSMax (2025): https://arxiv.org/abs/2501.19399
  - Dual Chunk Attention / ChunkLlama (2024): https://arxiv.org/abs/2402.17463 | https://github.com/HKUNLP/ChunkLlama
  - Qwen2.5-1M Technical Report (2025): https://arxiv.org/abs/2501.15383
  - Self-Extend (2024): https://arxiv.org/abs/2401.01325 | https://github.com/datamllab/LongLM
  - InfLLM (2024): https://arxiv.org/abs/2402.04617 | https://github.com/OpenBMB/InfLLM
  - InfLLM-V2 (2025): https://arxiv.org/abs/2509.24663

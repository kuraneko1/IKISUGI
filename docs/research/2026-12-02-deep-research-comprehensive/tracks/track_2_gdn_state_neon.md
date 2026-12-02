# DeepResearch Track 2 (DR-2): GDN (Gated DeltaNet) / Linear-RNN の状態数値精度・数値安定性・長文脈 (64K–1M) 劣化回復 徹底調査報告

- **対象システム**: `Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf`（64 層 = **GDN 48 層 + QSA v2 Sparse-MLA 16 層**、`ssm_state_size=128`, `ssm_v_heads=48`, `ssm_k_heads=16`） on **Tesla V100 32GB (`sm_70`, 80 SM, HBM2 900 GB/s, ネイティブ BF16 非対応・FP16 ハードウェア対応)**、最大 **1M コンテキスト**
- **調査対象リポジトリ（READ-ONLY 監査）**:
  - `/home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh`
  - `/home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu`
  - `/home/ryu/projects/qsa-mla/docs/`（`FINDINGS.md`, `SOURCES.md`, `ENGINE_DESIGN.md`, `docs/deep-research-20261202:docs/DEEP_RESEARCH_ACTION_PLAN_20261202.md`, `design/gdn-fp16-sr-state:docs/proposals/PROPOSAL_GDN_FP16_SR.md`）
- **子リサーチスレッド（Hydrogen High）**:
  - [DR-2a: GDN/Linear-RNN Web Literature & OSS Kernel Survey](t3-thread://v2/f7529fe1-f52f-41dd-93e8-560b530ec7fe/thread:delegated-task:command%3Amcp%3A8c3f3651-d990-478f-9bbb-99f60c81966c%3Adelegate-task%3A8e07da01-ad2f-4535-a1ba-9734e51a42d8)
  - [DR-2b: Adversarial Precision, WY Parity & sm_70 GDN Audit](t3-thread://v2/f7529fe1-f52f-41dd-93e8-560b530ec7fe/thread:delegated-task:command%3Amcp%3A8c3f3651-d990-478f-9bbb-99f60c81966c%3Adelegate-task%3A912f4866-a5e3-49f9-ac45-6e2a65256596)

### 技術分類定義（全手法へ厳密適用）
- **`[L0: 完全追加学習なし]`**: モデル重み・キャリブレーションデータともに不要。推論エンジン内のデータ型・丸め・クランプ・カーネル精度・同期修正のみで即時適用可能。
- **`[L1: キャリブレーションのみ]`**: 重み更新なし。少数キャリブレーションデータによる統計量計測・層/ヘッド別精度割当・固定スケーリング係数・ゲート校正のみ。
- **`[L2: エンジン大改修]`**: カスタム CUDA/Triton カーネル刷新、ウィンドウ再量子化バッファ・低ランクバイパス、TreeWY 検証・統合 Radix Cache 等の大規模ランタイム改修。
- **`[L3: モデル大改修]`**: アーキテクチャ変更・継続事前学習・蒸留・ポストトレーニングを伴うモデル側改修。

---

## 0. エグゼクティブ・サマリー（最重要結論）

本調査（2024–2026 年ライブ文献サーベイ + `IKISUGI-phase0` 全行監査 + `10^4–10^6` ステップ数値シミュレーション + `nvcc -arch=sm_70 -O3` 実コンパイル & `cuobjdump -sass` 解析）により、**単機 V100 32GB・1M コンテキスト運用における最重要の設計転換点**が判明した。

1. **PR #9（`FP16-SR`, 72 MiB）よりも「全 48 層 `FP32` 状態（144 MiB）」が単一バッチ 1M 運用では圧倒的パレート最適（`[L0: 完全追加学習なし]`）**:
   - **VRAM 収支**: `S[48]` を `uint16_t`（`72.00 MiB`）から `float`（**`144.00 MiB`**）へ拡張しても増分はわずか **`+72.00 MiB`（`+0.0703 GiB`）**。1M 時の空き VRAM `3.63 GiB` の **1.93%** に過ぎない（1M + 内蔵 MTP `Q8_0`/`Q4_0` 併用時でも `1.5+ GiB` 以上の余裕が残る）。
   - **HBM2 帯域・TPOT 影響**: デコード `T=1` の 48 層 R+W 増分は `+144.00 MiB`（`+150.99 MB`/tok）。V100 HBM2（ピーク 900 GB/s、実効 650–750 GB/s @ 48 CTA/80 SM）での追加レイテンシは **理論下限 `+0.168 ms/tok`、実測見込 `+0.20–0.25 ms/tok`**（`kInitVerMs[1] = 26.0 ms`, `qsa27b_engine.cu:658` の **`< 1%`**）。Prefill（`T=512`）ではチャンク群の前後 1 回のみのロード/ストアのため `< 0.5 µs/tok` と完全に無視可能。
   - **`sm_70` コンパイラ実測で発覚した PR #9 の重大な罠**: PR #9 リファレンス実装（`qsa_f32_to_fp16_sr` + `qsa_gdn_sr_rand`）を現行 `k_gdn_seq`（`__launch_bounds__(512)` → Volta 上限 64 reg/thread）に適用して `nvcc -arch=sm_70 -O3` でコンパイルした結果、**ホットループ内でローカルメモリ spill（`16 B stack frame, 3 STL (12 B) / 3 LDL (12 B)`）が発生**し、SASS 命令数が現行 BF16 比 **3.76×（`2,192 → 8,240` 命令、`~132 KiB` で Volta L1 I-cache 超過）**、分岐命令が **`24 → 472 BRA`** へ激増することが実証された。一方、**Full `FP32` `k_gdn_seq` は `1,376` SASS 命令・`0` spill・`24 BRA`・`0 F2F`** と全方式中最短・最クリーンである。
   - **100K–1M 精度の決定的格差**: `FP16-SR` は BF16-RTN の減衰凍結・書き込み消去を解消するものの、高残存率ヘッド（$g \approx 1$）では **ランダムウォーク分散** $\text{RelRMSE}_{\text{SR}} \approx 2^{-10}/\sqrt{6(1-g^2)}$ が蓄積し、$g=0.9999$ で **`2.26–2.82%`**、$g=0.99999$ で **`8.2–8.9%`**、$g=0.999999$ で **`~28%`** の誤差（および `STRATA_GDN_SR_SALT` 依存の 2–9% RMS 揺らぎ）を生じる。**Full `FP32`** は $g=0.9999$ で **`204×` 低誤差**、128 行ランク 1 GDN 10 万ステップで `Rel-L2 = 1.45e-5`（`FP16-SR` は `6.50e-3`、`BF16-RN` は `3.57e-2`）、完全決定論、保存時 `65,504` 飽和ゼロ、さらに `st_gdn` 非同期コミットでの `d_pos` 競合（P0-1）自体が構造的に消滅する。
2. **WY-Chunk vs 逐次再帰のパリティ乖離（`2.11%` → `0.0335%` へ `63×` 縮小可能）**:
   - `k_gdn_wy_recur`（`qsa27b_kernels.cuh:711-850`）は `max_chunk=512` 全体で `sm_S_f32` を FP32 保持し末尾 `L848` のみ BF16 書戻しするのに対し、`k_gdn_seq`（`L357, L366`）は **毎トークン BF16 RTN** する。$g=0.9999, T=512$ で状態 L2 が **`2.11%`**、出力が **`2.26%`** 乖離し、`--serve` の `split_pre`（`qsa27b_engine.cu:3708-3729`）や `--chunk` 変更で greedy 出力が分岐する直接原因となっている。Full FP32 化により乖離は **`0.0335%`（`63×` 縮小）** へ劇的に低減する。
   - **重要安全バグ発見**: `k_gdn_wy_prep`（`L699-702`）および `k_gdn_wy_recur`（`L748, L795, L838`）の Volta `HMMA.884` 用 `__float2half` は**非飽和変換**であり、$|x| \ge 65,520$ で `±Inf` → WMMA で `NaN` 汚染を起こす。Full FP32 状態下でも、`±65504` 飽和クランプまたはチャンクタイル一時 power-of-2 スケーリング（保存状態 `S` にフィードバックしない方式）を `[L0]` ガードとして導入すべきである。
3. **PR #9 仕様の FoRE カーネル漏れ & `IKISUGI-phase0` 既存バグ群**:
   - `IKISUGI-phase0` には既に PR #8（FoRE）の `k_gdn_tree_verify`（`kernels.cuh:430-517`）と `k_gdn_seq_indexed`（`kernels.cuh:555-593`）がマージ済みだが、PR #9 の 6 箇所切替リストから漏れている（計 8 箇所/4 カーネルの更新が必須）。
   - 現行 `qsa_f32_to_bf16`（`kernels.cuh:318-322`）は正規 NaN (`0x7FFFFFFF`) を `-0.0` (`0x8000`) へ破壊する既存バグを持つ。
   - `fore_round`（`engine.cu:2588`）は冒頭で `wait_async_gdn()` を呼んでおり、ドラフティング裏での `st_gdn` 非同期隠蔽を放棄している（性能改善余地）。
4. **Hybrid GDN ↔ QSA の役割分担と 64K–1M 劣化の本質**:
   - 最新研究（*How Do RNNs and Transformers Divide Labor*, `arXiv:2612.01267` および *Joint KV-Cache and Recurrent-State Quantization*, `arXiv:2611.38968`）により、GDN ハイブリッドでは **GDN 層＝Key Composer（文脈曖昧性解消済みキー合成）**、**QSA/Attention 層＝Content Reader（長距離精密検索）** と分業していることが解明された。ゆえに GDN 状態の数値ドリフトは GDN 内部に留まらず、後続 16 層の QSA-MLA へ渡る表現を汚染して 64K–1M 検索精度まで連鎖崩壊させる。

---

## 1. 全手法マスター比較表（`L0` / `L1` / `L2` / `L3` 分類）

| 技術 / 介入手法 | 分類 | 対象領域 | 48 層状態 VRAM | V100 `sm_70` TPOT / 実装負荷 | 100K–1M 精度・安定性評価 | 本構成への推奨度 |
| :--- | :---: | :--- | ---: | :--- | :--- | :---: |
| **Full FP32 GDN 状態 (`S[48]` を `float` 化)** | **`[L0: 完全追加学習なし]`** | 状態精度 | `144.00 MiB` (`+72 MiB`) | `+0.20–0.25 ms/tok` (`<1%`), `0` spill, `1,376` SASS / **実装極小** | **最高**（`10^5` 歩 Rel-L2 `1.45e-5`、stalling=0、SR 分散=0、WY↔seq 差 `63×` 縮小） | **最優先 (P0-1)** |
| **WY 内 `__float2half` 飽和クランプ / 一時タイル 2 冪スケール** | **`[L0: 完全追加学習なし]`** | WY 安定性 | `+0 B` | 無視可能（数命令）/ **実装極小** | `|S| >= 65520` 時の `HMMA.884` `Inf→NaN` 汚染を完全防止（保存状態非介入で scale-state feedback ゼロ） | **最優先 (P0-1 併設)** |
| **FP16 + 整数ハッシュ SR（PR #9 改訂版: 無 spill 化 + FoRE 2 カーネル追加）** | **`[L0: 完全追加学習なし]`** | 状態精度 | `72.00 MiB` (`+0`) | リファレンス実装は **spill + 8,240 SASS** で要改修；改修後も高 `g` 揺らぎ残存 | BF16-RN の CoT 暴走を完全解消（`2611.12127`）、ただし $g \ge 0.9999$ で `2.3–8.9%` SR ランダムウォーク誤差 | **マルチバッチ (`B>=8`) 時のみ採用** |
| **GPU 内 FP32 状態 + ホスト RAM チェックポイント FP16 圧縮** | **`[L0: 完全追加学習なし]`** | Prefix Cache | GPU `144 MiB` / Host `77.7 MiB/snap` | PCIe 転送半減（`~6 ms` 節約）/ **実装小** | 実行精度は完全 FP32、ホスト RAM 消費 (`kMaxSnaps=8`) は従来 `621 MiB` 据え置き | **推奨 (P0-2)** |
| **FP16 RTN 単独** | **`[L0: 完全追加学習なし]`** | 状態精度 | `72.00 MiB` | `1,760` SASS, `0` spill | BF16 より `8×` 精密だが **$g \ge 0.999512$ で減衰凍結・小更新消去**が残存 | **非推奨**（FP32 が上位互換） |
| **Kahan / Neumaier 補償再帰 (`FP16+FP16` / `FP16+INT8`)** | **`[L0: 完全追加学習なし]`** | 状態精度 | `108–144 MiB` | HBM 帯域 `>=` FP32 かつ **64 reg 超で重度 spill** | FP32 と同等の精度だがメモリ・帯域・レジスタ全てで **Full FP32 に完全パレート劣後** | **却下** |
| **列単位 Block-INT16 (+SR) (`+1.13 MiB`)** | **`[L0: 完全追加学習なし]`** | 状態精度 | `73.13 MiB` | 毎トークン追加 smem max 還元 + `__syncthreads()` | Rel-L2 `5.61e-4`（FP16-SR 比 `11.6×` 良）だが列内行外れ値に弱く、SR なしは $g \ge 0.999985$ で凍結 | **不採用**（72 MiB 制約不要） |
| **毎ステップ動的 absmax 量子化 (INT8/FP8/INT4)** | **`[L0: 完全追加学習なし]`** | 状態量子化 | `36–37 MiB` | 帯域半減 | **厳禁**: `scale–state feedback loop`（`2610.15139`）でノルム爆発 (`17→3.5e4`)・Rel-L2 `11.9%` 崩壊 | **厳禁** |
| **`fore_round` の `wait_async_gdn()` 遅延（ドラフト後へ移動）** | **`[L0: 完全追加学習なし]`** | 同期・性能 | `+0 B` | `st_gdn` 非同期コミットを MTP/DFly2 ドラフト裏へ隠蔽 | 数値不変・スループット純増（`engine.cu:2588`） | **推奨 (P0-3)** |
| **DAMP / STEPQuant 型 減衰寿命・感度ベース層別混合精度 (`FP32 + FP16-SR/INT8`)** | **`[L1: キャリブレーションのみ]`** | 状態精度 | `~84–108 MiB`（INT8 併用で `~45 MiB`） | 層別 `template<typename StateT>` なら軽微（`+0.05–0.12 ms/tok`） | **Qwen3.8-27B 実測済み（STEPQuant `2609.38169`）**。長寿命・高感度ヘッドを FP32 保護し帯域削減 | **マルチバッチ / 低 VRAM 機向け (P1)** |
| **ヘッド別固定 `2^-k` 静的スケール校正** | **`[L1: キャリブレーションのみ]`** | 状態レンジ | `+0 B` | 指数シフトのみ（SR と厳密可換） | 16-bit 状態や WMMA FP16 キャストで `|S| > 2^14` が出た際の動的スケール回避策（`2610.15139` 準拠） | **異常レンジ検出時の保険 (P1)** |
| **GDN 向け `alpha`/`dt_bias`/`beta` テスト時校正（MambaExtend 派生）** | **`[L1: キャリブレーションのみ]`** | 長さ外挿 | `+0 B` | 推論コスト増ゼロ | 無校正 `[L0]` 適用は消去/書込バランス破壊で危険。256K→1M で QSA YaRN 以外に GDN 劣化が出た場合のみ校正検証 | **検証保留 (P2)** |
| **DeciMamba / LongMamba 型 Global チャネル保護・トークン選別** | **`[L0]` / `[L1]`** | 長さ外挿 | `+0 B` | 選択ロジック追加 | Mamba S6 向け（LongBench-E 8.37%→17.33%）。GDN へ直接トークン間引きすると Delta 消去則が崩れるため **ヘッド寿命分類の理論基盤としてのみ転用** | **直接適用非推奨** |
| **LeapQuant (窓内高精度バッファ + 4 本 FP16 Compensator Tokens) / LRB + BDR** | **`[L2: エンジン大改修]`** | 状態量子化 | `~43 MiB` (`1.19 B/elem`) | 窓内バッファ + カスタムカーネル（B200 で 2.05–3.70×） | 毎ステップ再量子化を廃し FP32 並み精度で INT8 帯域化（`2609.38166`, `2610.15709`） | **高並列サービング時 (P2)** |
| **SinkState (オンザフライ局所 SVD 状態圧縮)** | **`[L2: エンジン大改修]`** (`[L0]` 学習不要) | 状態圧縮 | `28–45 MiB` (最大 2.6× 減) | オンライン SVD + 非同期統合カーネル | 線形注意の 85% を占める低ランク State Sink を活用（`2611.14246`）、4B–120B で最大 1.58× 高速化 | **高並列サービング時 (P2)** |
| **TreeWY（木構造 WY 投機検証）+ Unified Radix Cache (URC)** | **`[L2: エンジン大改修]`** | 投機検証 / Prefix Cache | 分岐スナップショット大幅減 | `k_gdn_tree_verify` の 2 枝上限撤廃・任意木対応 | Qwen3.5 35B/397B で受理長不変・メモリ激減（`2608.20961`）。多枝 FoRE/MFD 拡張時に有効 | **多枝ツリー拡張時 (P2)** |
| **Neumann 級数 `solve_tril` 置換（`2606.06034`）/ FlashQLA 1M CP（`2611.32039`）** | **`[L2: エンジン大改修]`** | WY / 並列 | 変化なし | 現行 `kGdnChunk=16` FP32 前進代入は既に `cond <= 15.04` で安定 | 単機 V100 では不要。マルチ GPU 1M Context Parallelism 時のみ FlashQLA が有効 | **単機 V100 不要** |
| **WY 内の FP16 WMMA 全廃（FP32 SIMT 化）** | **`[L2: エンジン大改修]`** | WY パリティ | 変化なし | **Volta `HMMA.884` 喪失で Prefill `>>2×` 低速化** | 対価が大きすぎる。Full FP32 状態 + 飽和クランプで WY↔seq 差は既に `0.0335%` | **却下** |
| **Stable GDN-2 / KDA / DeltaProduct / MesaNet / RWKV-7 / KLA / SWGDN / Opal OPD** | **`[L3: モデル大改修]`** | アーキテクチャ / 蒸留 | モデル依存 | 再学習・重み置換必須 | 対称消去（`2611.34051`）、チャネル別対角ゲート（`2510.26692`）、多段 Householder（`2502.10297`）、On-Policy 自己蒸留（`2609.31947`） | **既存 27B 重み維持では対象外 (P3)** |

---

## 2. トピック 1：100K–1M トークンにおける GDN 状態数値精度と V100 `sm_70` 解析

### 2.1 BF16 RTN が長文思考・長文脈で破綻する数理機構（`[L0]` 解析）

GDN の状態更新 $S_{t+1} = g_t S_t + k_t \delta_t^T$（ここで $g_t = \exp(\text{gate}_t) \in (0,1]$、$\delta_t = \beta_t (v_t - g_t S_t^T k_t)$）において、量子化丸め $\hat{s}_{t+1} = Q(g \hat{s}_t + u_t) = g \hat{s}_t + u_t + \varepsilon_t$ を毎トークン適用する際の **RTN 凍結（stalling）条件** は以下で厳密に与えられる：

$$(1 - g)|s| < \frac{1}{2}\text{ulp}(s) = 2^{-(p+1)} \cdot 2^{\lfloor \log_2 |s| \rfloor}$$

- **BF16 RTN（現行 `IKISUGI`、仮数 $p=7$ bit、`ulp(1.0) = 2^{-7} = 7.8125 \times 10^{-3}$）**:
  - $|s|=1.0^+$ で $1 - g < 2^{-8} = 3.906 \times 10^{-3}$、すなわち **$g \ge 0.996094$ で減衰が完全停止**する（$|s|=1.99$ では $g \ge 0.9980$）。
  - 同様に、$|u_t| < \frac{1}{2}\text{ulp}(s)$ の微小なデルタ書き込みは **100% 切り捨て（write erasure）** される。
  - **文献実証（*Lost in Rounding*, `arXiv:2611.12127`）**: 6 つのハイブリッド推論モデルで検証した結果、`bf16` RTN の丸めバイアスにより思考長（幾何平均）が **1.07×–1.27×** に膨張し、**Qwen3.5-9B** では 32K 上限到達が **118 → 223 回**へ倍増、正答率が **85.6% → 70.8%** へ急落、反復ループが頻発した。
  - **更新方向の反転（*Preserving Updates*, `arXiv:2610.15709`）**: 微小更新が丸め落ちする結果、量子化誤差はステップ間で強い時間コヒーレンスを持ち、特に更新方向と逆向きに丸められる事象が性能を致命的に毀損する。
- **FP16 RTN（仮数 $p=10$ bit、`ulp(1.0) = 2^{-10} = 9.7656 \times 10^{-4}$）**:
  - BF16 より `8×` 細かいが、依然として **$g \ge 0.999512$ で完全凍結**する。100K–1M 文脈で記憶を維持する長寿命ヘッド（有効時定数 $\tau = (1-g)^{-1} \ge 10^4$、すなわち $g \ge 0.9999$）では RTN 単独では不十分である。

### 2.2 FP16 + Stochastic Rounding (PR #9) の長所と「1M ステップでのランダムウォーク分散」の限界

PR #9（`PROPOSAL_GDN_FP16_SR.md`）が提案する 32-bit 整数ハッシュ SR は $\mathbb{E}[\varepsilon_t \mid \hat{s}_t] = 0$ を満たし、BF16-RTN の減衰凍結・書き込み消去を完全に解消する（非正規数域 $|x| \ge 2^{-56}$ でも 64-bit シフト比較により厳密不偏）。**しかし、SR は「バイアス」を消す代わりに「毎ステップ分散 $\operatorname{Var}(\varepsilon_t) \approx \frac{1}{6}\text{ulp}(s)^2$」を注入する**（*When Dynamic Scaling Fails*, `arXiv:2610.15139` の警告と完全一致）。

有効記憶地平 $\tau_{\text{eff}} = (1 - g^2)^{-1}$ にわたる定常ランダムウォーク誤差は次式に従う：

$$\operatorname{Var}(e_\infty) = \sum_{k=0}^{\infty} g^{2k}\,\mathbb{E}[\varepsilon^2] \approx \frac{\mathbb{E}[\text{ulp}(s)^2]}{6(1 - g^2)} \implies \text{RelRMSE}_{\text{SR}} \approx \frac{2^{-10}}{\sqrt{6(1 - g^2)}}$$

- $g = 0.999$: `0.89%`
- $g = 0.9999$（時定数 10K）: **`2.82%`**
- $g = 0.99999$（時定数 100K）: **`8.91%`**
- $g = 0.999999$（時定数 1M）: **`28.2%`**

さらに `STRATA_GDN_SR_SALT` を変えると独立ランダムウォークとなるため、高 $g$ ヘッドの状態座標はソルト変更ごとに **2–9% RMS** 変動する。

#### 数値シミュレーション実測（FP64 厳密解との比較、`/tmp/sim_gdn.c`, `/tmp/sim_gdn2.c` 検証済み）

**表 2-1: 強制スカラー再帰 $s_{t+1} = g s_t + u_t$, $u_t \sim \mathcal{N}(0, 0.05^2)$（32 軌跡 × 16 ソルト）**

| $g$ | ステップ $N$ | 真値 RMS | BF16-RN RMSE | FP16-RN RMSE | FP16-SR RMSE (SaltStd) | **Full FP32 RMSE** | Kahan FP16+16 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.99000` | `10^6` | `0.336` | `2.859e-3` | `4.948e-4` | `6.905e-4` (`6.786e-4`) | **`1.977e-7`** | `2.837e-7` |
| `0.99900` | `10^6` | `0.861` | `3.080e-2` | `4.466e-3` | `6.077e-3` (`6.063e-3`) | **`7.738e-6`** | `7.989e-6` |
| `0.99990` | `10^4` | `3.071` | `2.642e-1` | `2.624e-2` | `4.985e-2` (`4.969e-2`) | **`2.073e-4`** | `2.041e-4` |
| `0.99990` | `10^5` | `4.085` | `4.124e-1` | `4.571e-2` | `8.843e-2` (`8.963e-2`) | **`4.258e-4`** | `4.292e-4` |
| `0.99990` | `5×10^5` | `3.577` | `4.925e-1` | `5.129e-2` | `6.850e-2` (`6.844e-2`) | **`3.901e-4`** | `3.999e-4` |
| `0.99990` | `10^6` | `3.038` | `2.711e-1` | `4.314e-2` | `6.866e-2` (`6.930e-2`) | **`3.362e-4`** | `3.371e-4` |
| `0.99999` | `10^5` | `12.233` | `3.004e+0` | `4.580e-1` | `5.664e-1` (`5.718e-1`) | **`6.842e-3`** | `6.854e-3` |
| `0.99999` | `10^6` | `7.879` | `3.732e+0` | `4.886e-1` | `6.483e-1` (`6.523e-1`) | **`9.725e-3`** | `9.742e-3` |

**表 2-2: 微小ドリフト書き込み消去テスト（$s_0 = 1.0$, $u_t = +2 \times 10^{-4} < \frac{1}{2}\text{ulp}_{\text{FP16}}(1.0)$, $g=0.9999$）**

| $N$ | 厳密解 | **Full FP32** | BF16-RN | FP16-RN | FP16-SR ($\mu \pm \sigma$) |
|---:|---:|---:|---:|---:|---:|
| `1,000` | `1.09517` | **`1.09515`** | `1.00000` (凍結) | `1.00000` (凍結) | `1.09723 ± 0.00850` |
| `10,000` | `1.63214` | **`1.63199`** | `1.00000` (凍結) | `1.00000` (凍結) | `1.63562 ± 0.01509` |
| `100,000` | `1.99995` | **`1.99907`** | `1.00000` (凍結) | `1.00000` (凍結) | `1.99997 ± 0.00017` |

**表 2-3: 128 行ランク 1 GDN 列再帰（$g=0.9999, \beta=0.1$, $10^5$ ステップ）**

| $N$ ($\|s\|$) | **Full FP32 Rel-$L_2$** | BF16-RN | FP16-RN | FP16-SR | Block-INT16 (`73.1 MiB`) | Block-INT8 (`37.1 MiB`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1,000` (`2.320`) | **`7.73e-6`** | `3.00e-2` | `4.28e-3` | `5.90e-3` | `4.94e-4` | `1.31e-1` |
| `100,000` (`2.420`) | **`1.45e-5`** | `3.57e-2` | `4.68e-3` | `6.50e-3` | `5.61e-4` | `1.19e-1` |

### 2.3 V100 (`sm_70`) マイクロアーキテクチャ実測：`nvcc -arch=sm_70 -O3` & HBM2 収支

`IKISUGI-phase0` の実カーネルと PR #9 §2.4 コードを実際に **`nvcc -arch=sm_70 -O3 --ptxas-options=-v`** + **`cuobjdump -sass`** でコンパイルした結果、決定的な事実が判明した：

| カーネル (`sm_70`) | `launch_bounds` | Regs | Smem (B) | Stack / Spill (`STL`/`LDL`) | 総 SASS 命令数 | `BRA` | `F2F` | `LOP3`/`SHF` | `HMMA` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`k_gdn_seq` (Full FP32)** | `512` | `64` | `5,184` | **`0 B` / `0` / `0`** | **`1,376`** | `24` | `0` | `23` / `36` | `0` |
| `k_gdn_seq` (FP16-RTN) | `512` | `64` | `5,184` | `0 B` / `0` / `0` | `1,760` | `24` | `96` | — | `0` |
| `k_gdn_seq` (現行 BF16-RTN) | `512` | `64` | `5,184` | `0 B` / `0` / `0` | `2,192` | `24` | `0` | `181` / `153` | `0` |
| **`k_gdn_seq` (PR #9 FP16-SR)** | `512` | `64` | `5,184` | **`16 B` / `3 STL (12 B)` / `3 LDL (12 B)`** | **`8,240`** | **`472`** | `32` | `985` / `539` | `0` |
| `k_gdn_wy_recur` | `128` | `129` | `45,056` | `0 B` / `0` / `0` | `2,528` | `40` | `19` | — | `192` |

- **PR #9 が spill & 3.76× 命令膨張を起こした原因**: `__launch_bounds__(512)` は `sm_70`（65,536 regs/SM で 2 CTA/SM を維持）においてスレッド当たり **64 レジスタ上限**を強制する。`k_gdn_seq` 内で `RPG=32` 要素が `#pragma unroll` され、しかも `y == nullptr` と `y != nullptr` の 2 経路（計 **64 回**）に `qsa_gdn_sr_rand` + 4 分岐/64-bit 演算を含む `qsa_f32_to_fp16_sr` がインライン展開されるため、64 レジスタを超過してホットループ内ローカルメモリ spill、`472 BRA`、`~132 KiB` SASS（Volta L1 I-cache 超過）を招く。
- **Full FP32 の HBM2 帯域コストは 1% 未満**:
  - 1 層状態 = $128 \times 48 \times 128 = 786,432$ 要素（`1.50 MiB` @ 16-bit、`3.00 MiB` @ FP32）。48 層計 **`72.00 MiB` vs `144.00 MiB`**。
  - `k_gdn_seq`（Decode `T=1`, 48 CTA/80 SM = 60% SM 稼働）の R+W：`144 MiB` → `288 MiB`（増分 `+150.99 MB`）。V100 HBM2（理論 900 GB/s、実効 650–750 GB/s）で **`+0.168 ms`（理論下限）〜 `+0.20–0.25 ms`（実効）**。Plain Decode `26.0 ms/tok`（`qsa27b_engine.cu:658`）に対し **`< 1.0%`**。
  - `k_gdn_tree_verify`（`dim3(HV, 2) = 96` CTA、read-only）：1 層 3.0 MiB は V100 L2 (`6 MiB`) に収まるため Branch 0/1 で L2 ヒットし、増分は `+0.08–0.11 ms`。
  - `k_gdn_wy_recur`（Prefill `T=512`）：チャンク群の先頭で 1 回ロード、末尾で 1 回ストアのみ。増分 `+0.28 MiB/tok`（`< 0.5 µs/tok`）。
  - `save_state_blob` / `restore_state_blob`（`engine.cu:1814-1862`）：`77.66 MiB` → `149.66 MiB`（`kMaxSnaps=8` でホスト RAM `621 MiB → 1.17 GiB`、PCIe Gen3 x16 転送 `+6 ms`）。※ホスト RAM・PCIe を抑えたい場合は GPU 内 FP32 維持のままチェックポイントのみ FP16 保存（`[L0]`）が可能。

### 2.4 他方式（Kahan / Block-FP / DAMP / STEPQuant / LeapQuant / LRB+BDR / SinkState）の位置づけ

- **Kahan / Neumaier 補償再帰（`[L0]`）**: `FP16 + FP16` は `144 MiB`・`288 MiB R+W/tok` と Full FP32 と同コストでありながらレジスタ保持量が倍増（`s_hi[32] + s_lo[32] = 64 regs` で重度 spill）。`FP16 + INT8`（`108 MiB`）も 36 MiB しか浮かない。**Full FP32 に完全パレート劣後するため却下**。
- **Per-Column Block-INT16 (`73.13 MiB`, `[L0]`)**: `rg=0..3` の 4 スレッドが 1 列 128 行を担当するレイアウトに適合し、FP16-SR より 11.6× 高精度（`5.61e-4`）だが、毎トークンの追加 smem max 還元 + `__syncthreads()` が必要で、列内特定行の外れ値（`SinkState` / `LeapQuant` が指摘）で精度が落ち、SR なしでは $g \ge 0.999985$ で凍結する。
- **DAMP (`arXiv:2608.27513`, `[L1]+[L2]`) & STEPQuant (`arXiv:2609.38169`, `[L1]+[L2]`, Qwen3.8-27B 実測済み)**: 減衰寿命（時間軸）と Key 行/Value 列感度（空間軸）で高リスク成分を FP16/FP32 に残し他を 6–8 bit 化。**`batch >= 8–32` のマルチバッチサービング**で GDN 状態が GB 級になる環境では最強解（STEPQuant は SGLang で総メモリ最大 68.7% 削減）。一方、単一バッチ V100（72 MiB 増分が空き VRAM の 1.93%）では Full FP32 が実装・精度・速度の全軸で優る。
- **LeapQuant (`arXiv:2609.38166`, `[L0]+[L2]`) & LRB+BDR (`arXiv:2610.15709`, `[L0]+[L2]`)**: 窓内は高精度バッファで保持し窓末のみ再量子化（+ 4 本の FP16 Compensator Tokens）または低ランクバイパス＋方向丸め（BDR）。毎ステップ動的 absmax の破綻（`2610.15139`）を避けつつ INT8 帯域（`~1.19 B/elem`）を実現する高スループット・マルチバッチ向け `[L2]` 解。

---

## 3. トピック 2：WY-Chunk 並列再帰 vs 逐次再帰の数値ドリフト & パリティ監査

### 3.1 `qsa27b_kernels.cuh` 行別パリティ照合表

| 処理段階 | 逐次パス (`k_gdn_seq` / `tree_verify` / `seq_indexed`) | WY-Chunk パス (`kGdnChunk=16`, `L597`) | パリティ・数値評価 |
| :--- | :--- | :--- | :--- |
| $\alpha, \beta$ 射影 | `T <= gemm_t`: `k_gdn_ab`（`kernels.cuh:154-172`、FP32 `float4` warp 還元） | `T > gemm_t`: `cublasSgemm` + `k_gdn_gb`（`engine.cu:1278-1280`, `kernels.cuh:174-180`） | 還元順序の微小差（`~1e-6`）のみ。`d_softplus` / `d_sigm` は同一。**$\beta \in (0,1)$ 厳密保証**（`2*sigmoid` ではない）。 |
| Conv1D + SiLU + QK L2Norm | `k_conv_seq` (`L182-211`), `k_conv_tree_verify` (`L393-427`), `k_conv_seq_indexed` (`L520-552`) | `k_conv_prefill` + `k_conv_hist_update` (`L214-247`, `T>=3` ガード `engine.cu:1291`) | **ビット完全一致**（FP32、`2*HK=32` QK ヘッドへ `rsqrtf(ss + eps)` 適用、$\|k\|_2 \le 1$）。 |
| $q$ スケーリング | `* rsqrtf((float) S)`（`L372`, `L494`） | `* inv_sqrt_s`（`L752, L809`） | 同一係数 $1/\sqrt{128}$、FP32 内積後に適用。 |
| 三角求解 $(I+A)^{-1}$ | N/A | `k_gdn_wy_prep`（`L674-683`）で **`s_A`, `s_M`, `s_L` すべて FP32**（`FLA_TRIL_PRECISION=ieee` 相当） | $\|k\|=1, \beta \in (0,1)$ より $I+A$ の対称部は $\ge \frac{1}{2}I$。敵対的 2,300 試行で **`max\|M_ij\| = 1.0000`, `max cond(I+A) = 15.04`** と極めて良好。 |
| 減衰指数 $\exp(C_i - C_j)$ | 毎ステップ `__expf(gate)` (`L346`) | $C_i - C_j \le 0 \implies \text{decay} \le 1.0$（オーバーフローなし）。`W_buf`, `Q_sc_buf`, `K_sc_buf` は **`__half`** (`L699-702`)、`U_buf`, `L_buf`, `G_end_buf` は **`float`** | 急減衰ヘッド（`gate < -1.04/tok`, $C_i < -16.6$）では `Q_sc`/`W` が FP16 ゼロ（$< 2^{-24}$）へ落ちるが物理的に減衰済みで無害。 |
| **状態保持・WMMA 精度** | **毎トークン `s[r]` を BF16 RTN**（`L357, 366`, `L479, 488`, `L587`） | **`sm_S_f32` を全チャンク (`t_chk`) FP32 保持**し、末尾 `L848` のみ BF16 ストア。各チャンク内 WMMA 用に `sm_S_h`, `sm_delta_h` を `__float2half` (`L748, 795, 838`) | **① 最大のパリティ乖離源（§3.2）**。<br>**② 非飽和 `__float2half` による `Inf→NaN` 危険（§3.3）**。 |

### 3.2 Prefill vs Decode・`--serve` `split_pre` による出力分岐の定量化

`qsa27b_engine.cu:1297-1316` では `T >= 16 && !verify` のとき `t_chk = floor(T/16)*16` トークンを `k_gdn_wy_recur`（全チャンク FP32 累積・末尾 1 回のみ BF16 量子化）で処理し、端数 `rem = T % 16` トークンのみ `k_gdn_seq`（毎トークン BF16 RTN）で処理する。さらに `--serve` モード（`engine.cu:3708-3729`）はプロンプト末尾近傍のトークン `248045` で `split_pre` 分割を行うため、**1-shot CLI と `--serve` で `k_gdn_wy_recur` と `k_gdn_seq` の適用境界が変化し、毎トークン BF16-RTN 回数が変わる**（`DEEP_RESEARCH_ACTION_PLAN_20261202.md` P0-3 の「128t greedy 分岐」の主要因の一つ）。

**表 3-1: `T = 512`（`max_chunk = 512`）における WY vs 逐次再帰の相対 L2 乖離（対 FP64 参照）**

| $g$ | `seq_BF16` vs Ref (State) | `WY_BF16` vs Ref (State) | `WY_BF16` vs `seq_BF16` (State) | `WY_BF16` vs `seq_BF16` (Output[-1]) | **`WY_FP32` vs `seq_FP32` (State)** |
|---:|---:|---:|---:|---:|---:|
| `0.9000` | `3.88e-3` | `1.68e-3` | `4.17e-3` | `2.89e-3` | — |
| `0.9900` | `1.10e-2` | `1.70e-3` | `1.12e-2` | `9.71e-3` | **`3.04e-4`** |
| `0.9990` | `2.00e-2` | `1.71e-3` | `2.01e-2` | `2.03e-2` | **`3.28e-4`** |
| `0.9999` | `2.11e-2` | `1.67e-3` | **`2.11e-2` (2.11%)** | **`2.26e-2` (2.26%)** | **`3.35e-4` (0.0335%, 63× 縮小)** |

### 3.3 `k_gdn_wy_recur` 内の Volta `HMMA.884` 非飽和 `__float2half` の NaN 対策（`[L0]`）

Full FP32 状態（`S[48]`）へ移行した後も、`k_gdn_wy_recur` は Volta Tensor Core（`HMMA.884`）を使うため `sm_S_h = __float2half(sm_S_f32)`（`L748, L838`）および `sm_delta_h = __float2half(dv)`（`L795`）を実行する。CUDA 標準 `__float2half` は $|x| \ge 65,520$ を **`±Inf`** へ丸めるため、`wmma::mma_sync` の内積で `0 * Inf = NaN` が発生しチャンク全体が崩壊するリスクがある（OSS `llama.cpp` でも FP16 経路の非単調劣化が報告済み）。

- **最小 `[L0]` 対策**: `__float2half(fminf(fmaxf(x, -65504.0f), 65504.0f))` による飽和クランプ（`L699-702, L748, L795, L838`）。
- **上位 `[L0]` 対策（保存状態非介入のタイル一時スケーリング）**: もし Gate 1 診断で $|S| > 2^{14}$ のヘッドが検出された場合、チャンク先頭で `sm_S_f32` のタイル最大値から 2 冪スケール $2^k$ を取り、`sm_S_h = __float2half(sm_S_f32 * 2^{-k})` で `HMMA.884` を実行後に `sm_ws` / `sm_qs` へ FP32 で $2^k$ を掛け戻す。**保存状態 `S` 自体をスケーリングしないため、`arXiv:2610.15139` の scale–state feedback loop が一切発生せず**、Volta Tensor Core 速度と無限ダイナミックレンジを両立できる。

---

## 4. トピック 3：長さ外挿・忘却ゲート / Beta 校正（`L0` / `L1` / `L3`）

### 4.1 Mamba 系外挿トリック（DeciMamba / LongMamba / MambaExtend / ReMamba）の GDN 転用評価

| 手法（検証済みソース） | 分類 | 原手法の仕組みと成果 | Qwen3.8-27B GDN（64K–1M）への転用可否 |
| :--- | :---: | :--- | :--- |
| **DeciMamba** (`arXiv:2406.14528`, ICLR 2025) | `[L0]` | S6 層の受容野解析に基づき重要度の低いトークンを推論時に間引き（decimation）。Mamba-1.4B の LongBench-E `8.37% → 13.38%`、最大 25× 外挿。 | **直接適用不可**: GDN はランク 1 消去 $(I - \beta_t k_t k_t^T)$ と書込が結合しており、トークン間引きで上書きタイミングが狂う。 |
| **LongMamba** (`arXiv:2504.16053`, ICLR 2025) | `[L0]` | 隠れチャネルを Local / Global に二極分類し、Global チャネルの不要トークン汚染をフィルタリング。LongBench-E `8.37% → 17.33%`。 | **概念のみ転用可（`[L1]` 保護基準）**: GDN ヘッドの減衰寿命 $\tau_h = (1-\bar{g}_h)^{-1}$ による長寿命 Global ヘッド同定は **DAMP / STEPQuant** に直結。 |
| **MambaExtend** (`OpenReview: LgzRo1RpLS`, ICLR 2025) | `[L1]` | 重み凍結のまま離散化ステップ $\Delta t$ の層別スケール係数をゼロ次/勾配最適化で校正。2K → 64K（32×）外挿。 | **無校正適用は危険・校正前提なら検証余地あり**: `alpha`（`ssm_a * softplus(a + dt)`）の縮小は減衰緩和になるが、同時に旧キー消去不足による状態飽和を招く。256K→1M で実測劣化が確認された場合のみ `[L1]` 校正。 |
| **ReMamba** (`arXiv:2408.15496`, EMNLP 2025) | `[L2]`/`[L3]` | 2 段階選択圧縮＋長系列適応（LongBench +3.2 pts）。 | 推論 2 パス化／追加調整が必要であり、QSA-MLA 16 層が検索を担う本モデルでは優先度低。 |
| **SinkState** (`arXiv:2611.14246`) / **SEED** (`arXiv:2611.06084`) | `[L0]`/`[L2]` | GDN/Mamba-2 状態の **~85% が低ランクの Linear Attention Sink 部分空間**に集中することを発見。オンザフライ局所 SVD でメモリ最大 2.6× 減・デコード最大 1.58× 高速化。 | **重要理論根拠**: Sink 部分空間に外れ値が集中するため、無差別量子化や動的 absmax が崩壊する。Full FP32 維持（または Compensator 保護）の妥当性を裏付け。 |

### 4.2 テスト時 `alpha` クランプ・`beta` チューニングおよび先端線形注意系譜の整理

- **テスト時 `alpha`/`beta` 介入の現状**: 2024–2026 年の査読・arXiv 文献を網羅調査した結果、Gated DeltaNet の 64K–1M 外挿に対して **重み・校正なしで普遍的に効く `[L0]` の `alpha` 減衰スケーリングや `beta` 温度調整公式は確立されていない**。特に **Qwen3.8-27B** は公式に **ネイティブ 256K → YaRN による 1M 拡張**（`arXiv:2608.30320`）が設計されており、長距離検索の主役は 16 層の QSA-MLA 側にある。よって、`alpha`/`beta` に不用意な `[L0]` ハックを入れる前に、まず **GDN 状態の Full FP32 化による数値ドリフト完全除去**を先行し、それでも 256K–1M で特定の忘却/飽和が観測された場合に限り `[L1]` で層別 `dt_bias` 補正・`g_max` 上下限校正を検証すべきである。
- **アーキテクチャ系譜からの設計教訓（`[L3: モデル大改修]`）**:
  - **Kaczmarz Linear Attention (`arXiv:2605.08587`)**: 有効ステップサイズ $\beta_t = \eta_t / (\|k_t\|_2^2 + \epsilon)$ のキーノルム正規化が外挿安定性を決定づける。`IKISUGI` では `k_conv_*`（`kernels.cuh:203, 235`）で既に L2 正規化済み（$\|k\|_2 \approx 1$）であり、この安定条件を満たしている。
  - **Stable Gated DeltaNet-2 (`arXiv:2611.34051`)** & **GDN-2 (`arXiv:2605.22791`)**: 消去・書込ゲート分離による非対称演算子（non-normal）は長文脈で指数的状態成長を起こすため、対称消去と減衰制御残差書込が必要。現行 Qwen3.8 GDN は対称消去 $(I - \beta_t k_t k_t^T)$ + $\beta_t \in (0,1)$ のため理論上非膨張（$\|s_c'\|^2 \le g^2\|s_c\|^2 + v_c^2$）が保証される。
  - **Kimi Linear / KDA (`arXiv:2510.26692`)**, **DeltaProduct (`arXiv:2502.10297`)**, **MesaNet (`arXiv:2506.05233`)**, **RWKV-7 (`arXiv:2503.14456`)**, **SWGDN (`arXiv:2611.33257`)**: チャネル別対角ゲートや多段 Householder 積・テスト時リッジ最適化は次世代 `[L3]` の方向性であり、既存 `Qwen3.8-27B` 重みには適用不可。

---

## 5. トピック 4：Hybrid GDN ↔ QSA 相互作用精度 & `IKISUGI-phase0` 状態整合性監査

### 5.1 ハイブリッド分業構造と連鎖劣化（`arXiv:2612.01267`, `2611.38968`, `2601.01972`）

1. **Key Composer（GDN）× Content Reader（QSA-MLA）の分業（`arXiv:2612.01267`）**:
   - Qwen3.5 等の分析により、上流の GDN 層は局所 `conv1d` シフトと再帰状態輸送によって「曖昧性解消済みのキー表現」を合成（Key Composer）し、下流の Global/Sparse Attention 層がそのキーを使って長距離メモリから精密に値を取り出す（Content Reader）ことが実証された。
   - **帰結**: GDN 状態の BF16 RTN 凍結や `conv1d` 不整合は、GDN 層単体の精度低下に止まらず、**後続 16 層の QSA-MLA インデクサ選択と Sparse Attention 検索精度を連鎖的に破壊する**。
2. **KV 4-bit 先行 + GDN 高精度維持のパレート最適性（`arXiv:2611.38968`）**:
   - ハイブリッドでは「検索は KV 律速、推論は GDN 状態律速」であり、現在の `qsa-mla` の方針（MLA `c_kv` Q4_0 + `k_rope` Q8_0 による 7.88 GiB/1M 圧縮 ＋ GDN 状態の高精度維持）は理論最適解と完全に整合する。さらに GDN 状態を BF16 から Full FP32 へ引き上げることで推論側律速を完全解消できる。
3. **Hidden State Poisoning Attacks（HiSPAs, `arXiv:2601.01972`）**:
   - 特定フレーズが強忘却遷移を誘発し固定状態を上書きする脆弱性が報告されている。Full FP32 化は数値丸め由来の劣化を防ぐが、モデル固有の忘却耐性には QSA 16 層による長距離バックアップが不可欠。

### 5.2 `IKISUGI-phase0` コードベース状態整合性監査（Exact Line Audit）

| 監査項目 | 対象ファイル・行番号 | 状態 | 詳細と推奨アクション |
| :--- | :--- | :---: | :--- |
| **1. `qsa_f32_to_bf16` の NaN 破壊バグ** | [qsa27b_kernels.cuh:318-322](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L318-L322) | **既存バグ (`[L0]`)** | CUDA 正規 NaN (`0x7FFFFFFF`) が `(0x7FFFFFFF + 0x8000) >> 16 = 0x8000`（`-0.0`）へサイレント変換される。Full FP32 移行で完全消滅。 |
| **2. PR #9 の FoRE カーネル見落とし** | [qsa27b_kernels.cuh:430-517](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L430-L517) (`k_gdn_tree_verify`), [L555-593](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L555-L593) (`k_gdn_seq_indexed`) | **仕様漏れ (`[L0]`)** | PR #9 の 6 箇所切替リストに未記載。`S[48]` の型変更（FP32 または FP16-SR）時は必ずこの 2 カーネル（`L459,479,488` と `L571,587,592`）も同時更新必須。 |
| **3. WY 内の非飽和 `__float2half` NaN 危険** | [qsa27b_kernels.cuh:699-702](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L699-L702), [L748,795,838](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L748-L838) | **潜在危険 (`[L0]`)** | `\|x\| >= 65520` で `±Inf` となり `HMMA.884` が `NaN` を生成。飽和クランプ `[-65504, 65504]`（またはタイル一時 2 冪スケール）を追加すべき。 |
| **4. `st_gdn` 非同期同期 & `fore_round` の早期待機** | [qsa27b_engine.cu:1765-1780](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L1765-L1780), [L1800](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L1800), [L2441-2458](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2441-L2458), [L2588](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2588) | **安全＋性能改善余地 (`[L0]`)** | 現行 BF16 および **Full FP32** は `d_pos` を参照しないため `st_gdn` vs `st` (`mtp_kv_only`) のデータ競合は**ゼロ**（PR #9 SR 採用時のみ `pos0` 値渡し契約が必須）。なお `fore_round`（`L2588`）は冒頭で `wait_async_gdn()` しており、MTP/DFly2 ドラフト裏への `st_gdn` 隠蔽を失っている（`forward_tree` 直前まで遅延可能）。 |
| **5. `fore_mode` 動的切替時の MTP KV ホール** | [qsa27b_engine.cu:3105](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L3105), [L3692-3697](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L3692-L3697), [L3886](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L3886) | **軽微エッジケース (`[L0]`)** | `fore_mode == 0` / `dfly2_round` は `kc_mtp` を更新せず `save_ckpt` も `kc_mtp` 有効長を記録しない。固定 `fore_mode=2` 運用なら安全。 |
| **6. `conv[48]`・`StateCheckpoint`・`idx_k_pre` 整合性** | [qsa27b_kernels.cuh:182-247,393-427,520-552](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L182-L247), [qsa27b_engine.cu:1291-1296,1814-1862,3680-3704](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L1814-L1862) | **検証済み正常** | 全 4 種の `k_conv_*` が FP32 `[t-3, t-2, t-1]` で完全整合（`T>=3` ガード済）。`save_state_blob`/`restore_state_blob` は `wait_async_gdn()` 同期、4-token 端数リング `tail_off = ((cur_pos/4)*4) & 4095` 保存、`cl < sprompt.size()` による `snap_top_blocks` 再充填（`fresh >= 1`）まで堅牢に実装済み。 |

---

## 6. 優先度付き実行ロードマップ（`IKISUGI-phase0` + `qsa-mla` / V100 32GB `sm_70`）

1. **P0-1 (`[L0: 完全追加学習なし]`, 即時推奨)**: **GDN 48 層状態 `S[48]` を BF16 RTN (`72 MiB`) → Full `FP32` (`144 MiB`) へ直接移行 + WY `__float2half` 飽和クランプ追加**
   - 変更対象: `S[i]` (`float*`, `engine.cu:834, 1158, 1815, 1824, 1844`)、全 4 カーネル（`k_gdn_seq` `L323-390`、`k_gdn_tree_verify` `L430-517`、`k_gdn_seq_indexed` `L555-593`、`k_gdn_wy_recur` `L711-850`）、WY 飽和クランプ（`L699-702, L748, L795, L838`）。
   - 効果: VRAM 増わずか `+72 MiB`（空き 3.63 GiB の 1.93%）、TPOT 増 `< 1%`（`+0.20–0.25 ms`）、`k_gdn_seq` 命令数 **37% 削減**（`2,192 → 1,376` SASS, 0 spill）、NaN 破壊バグ解消、長文 `<think>` 暴走・1M SR ランダムウォーク誤差完全排除、WY↔逐次パリティ **63× 改善**（`2.11% → 0.0335%`）、`st_gdn` `d_pos` 競合ゼロ。
   - **検証ゲート**: 16K–32K `<think>` 完了率・平均思考長、64K–256K RULER/構造化リコール、`--serve` vs 1-shot 128t greedy 一致率、および 1M Plain / DFly2 / Native MTP の `tok/s`・`PB_GDN_RECUR` 実測。
2. **P0-2 (`[L0: 完全追加学習なし]`)**: **ホスト RAM チェックポイントの FP16 圧縮オプション + `fore_round` の `wait_async_gdn()` 遅延（`engine.cu:2588`）**
   - `save_state_blob` / `restore_state_blob` のホスト側スナップショットのみ FP16（または FP32 選択式）とし、ホスト RAM `621 MiB`・PCIe 転送時間を維持しつつ GPU 実行精度を FP32 化。
3. **P1 (`[L1: キャリブレーションのみ]`, 診断ベース)**: **48 層 × 48 ヘッドの `g_max`・`|S|`・`|v|` レンジ実測プロファイリング（64K–256K）**
   - 実機で `p99.99(|S|)` が `2^14 (16,384)` に接近する層/ヘッドの有無を確認。接近が観測された場合のみ `k_gdn_wy_recur` へ「保存状態非介入のタイル一時 2 冪スケール WMMA」を適用。
   - 256K→1M 領域で QSA-MLA (YaRN) 以外に GDN 由来の忘却/飽和が確認された場合のみ、DAMP/STEPQuant 式に Global 長寿命ヘッドを特定したうえで `[L1]` `dt_bias` 校正を検証。
4. **P2 (`[L2: エンジン大改修]`, マルチバッチ / 多枝ツリー拡張時のみ)**:
   - 単一 V100 で複数セッション同時サービング（`batch >= 8`）へ拡張する場合は、**STEPQuant (`2609.38169`)** / **DAMP (`2608.27513`)** の層別混合精度または **LeapQuant (`2609.38166`)**（窓内高精度バッファ + 4 本 FP16 Compensator）＋ **無 spill 改修版 FP16-SR** を導入。
   - FoRE を 3 枝以上の任意ドラフト木（MFD 等）へ拡張する場合は **TreeWY (`2608.20961`)** を採用し、`k_gdn_tree_verify` の 2 枝固定制約を撤廃。

---

## 7. 検証済み一次ソース・参考文献一覧（Verified Bibliography）

*(全 URL は本調査のライブ Web 検索または `qsa-mla/docs/SOURCES.md` にて実在確認済み)*

| 略称 / タイトル | 著者 / 発表時期 | 検証済み URL | 分類 | 本調査での核心知見 |
| :--- | :--- | :--- | :---: | :--- |
| **Lost in Rounding**: *bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer* | Weng, Chen, Liu (PayPal AI), Nov 2026 | https://arxiv.org/abs/2611.12127 | `[L0]`/`[L2]` | `bf16` RTN 状態で思考長 1.07–1.27× 膨張、Qwen3.5-9B 精度 85.6%→70.8%。SR で FP32 並みに回復。 |
| **When Dynamic Scaling Fails**: *A Scale–State Feedback Governs Recurrent-State Quantization* | Yuhang Jiang, Oct 2026 | https://arxiv.org/abs/2610.15139 | 解析 (`[L0]`/`[L1]`) | 毎ステップ動的 absmax は scale–state feedback でノルム爆発（17→3.5e4）。SR の長ステップ分散ノイズと素朴な初期層偏重保護の罠を警告。 |
| **Preserving Updates in Low-Bit Recurrent State Quantization** (LRB + BDR) | arXiv:2610.15709, Oct 2026 | https://arxiv.org/abs/2610.15709 | `[L0]`+`[L2]` | 微小更新丸め落ちのステップ間コヒーレンスを解明。低ランクバイパス (LRB) + 方向丸め (BDR) で最大 5.3× 圧縮・1.9× 高速化。 |
| **DAMP**: *Decay-Aware Mixed-Precision Recurrent-State Quantization* | Tao Zhang et al., Aug 2026 | https://arxiv.org/abs/2608.27513 | `[L1]`+`[L2]` | 減衰寿命×誤差エネルギーに基づく FP16+INT8（~9.9 b/elem）混合精度。同幅なら仮数 10-bit の FP16 が BF16 より高精度。 |
| **LeapQuant**: *Efficient Linear Attention with Accurate Recurrent State Quantization* | Pan, Xi, Han, Stoica et al., Sep 2026 | https://arxiv.org/abs/2609.38166 / https://github.com/leapquant/LeapQuant | `[L0]`+`[L2]` | 窓内高精度蓄積（Per-Window）+ 4 本 FP16 Compensator Tokens。実効 `~1.19 B/elem` でカーネル 2.05–3.70× 高速化。 |
| **STEPQuant**: *When and Where Errors Matter in Delta-Rule Recurrent State Quantization* | Yao, Wei et al., Sep 2026 | https://arxiv.org/abs/2609.38169 | `[L1]`+`[L2]` | **Qwen3.8-27B 直接実測**。時空間感度による 6-bit 状態量子化で FP32 肉薄・SGLang 総メモリ最大 68.7% 削減。 |
| **Joint KV-Cache and Recurrent-State Quantization** | arXiv:2611.38968, Nov 2026 | https://arxiv.org/html/2611.38968v1 | 解析 (`[L0]`/`[L1]`) | ハイブリッドは「検索は KV 律速、推論は GDN 状態律速」。KV 4-bit 先行 + GDN 高精度維持がパレート最適。 |
| **SinkState**: *On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving* | Haolin Jiang et al., Nov 2026 | https://arxiv.org/abs/2611.14246 | `[L0]`/`[L2]` | Linear Attention Sink（低ランク部分空間集中）を発見。オンザフライ SVD でピーク状態メモリ最大 2.6× 減・デコード 1.58×。 |
| **SEED** | arXiv:2611.06084, Nov 2026 | https://arxiv.org/html/2611.06084v1 | `[L0]`/`[L2]` | Qwen3.8-Flash-Next 等で GDN 状態の ~85% がランク 1 State Sink であることを報告。 |
| **Gated Delta Networks**: *Improving Mamba2 with Delta Rule* | Songlin Yang et al., ICLR 2025 | https://arxiv.org/abs/2412.06464 | `[L3]` | GDN 原論文およびチャンク並列 WY 表現の定式化。 |
| **When Good Enough Is Optimal**: *Multiplication-Only Matrix Inversion Approximation for Quantized GDN* | Luoming Zhang et al., Jun 2026 | https://arxiv.org/abs/2606.06034 | `[L2]` | 量子化 GDN 向け `solve_tril` の打ち切り Neumann 級数＋残差補正による行列積のみ近似。 |
| **Gated KalmaNet** | Liangzu Peng et al., Nov 2025 | https://arxiv.org/abs/2511.21016 | `[L3]` | テスト時リッジ回帰の悪条件化に対する適応正則化と Chebyshev 反復。 |
| **Gated DeltaNet-2** / **Stable Gated DeltaNet-2** | Hatamizadeh et al., May 2026 / Zhang et al., Nov 2026 | https://arxiv.org/abs/2605.22791 / https://arxiv.org/abs/2611.34051 | `[L3]` | 非対称消去（non-normal）による指数的状態爆発を証明し、対称消去＋減衰制御残差書込で $O(\sqrt{T})$ 上界を保証。 |
| **FlashQLA**: *Efficient Context Parallelism for Gated DeltaNet* | Xi Lin et al., Nov 2026 | https://arxiv.org/abs/2611.32039 | `[L2]` | 1M コンテキスト向け TileLang CP。減衰境界補正と FP32 累積遷移の必須性を実証。 |
| **TreeWY**: *Speculative Verification for Gated DeltaNet Hybrids* | Sneha M. Ghantasala, Aug 2026 | https://arxiv.org/abs/2608.20961 | `[L2]` | 木構造 WY 変換で投機検証時の分岐スナップショットを撤廃（Qwen3.5 35B/397B 検証）。 |
| **How Do RNNs and Transformers Divide Labor** | Cheng et al., Dec 2026 | https://arxiv.org/abs/2612.01267 | 解析 | ハイブリッドで RNN/GDN 層＝Key Composer、Global Attention 層＝Content Reader という分業を実証。 |
| **On the Design of Qwen3.8-Next Architecture** | Qwen Team (Alibaba), Aug 2026 | https://arxiv.org/abs/2608.30320 | `[L3]` | GDN + QSA（軽量インデクサ MQA 4Q/1K）、Gated Residual、256K ネイティブ→YaRN 1M 拡張。 |
| **Rethinking Efficient Attention** / **Beyond State Capacity** / **HiSPAs** | Qiao et al. (2026) / Yarden et al. (2026) / Le Mercier et al. (2026) | https://arxiv.org/abs/2606.15378 / https://arxiv.org/abs/2610.19709 / https://arxiv.org/abs/2601.01972 | 解析 | Large-Window Laziness、深さ方向関連性遅延、短フレーズによる再帰状態忘却攻撃 (HiSPAs)。 |
| **DeciMamba** / **LongMamba** / **MambaExtend** / **ReMamba** | ICLR 2025 / EMNLP 2025 | https://arxiv.org/abs/2406.14528 / https://arxiv.org/abs/2504.16053 / https://openreview.net/forum?id=LgzRo1RpLS / https://arxiv.org/abs/2408.15496 | `[L0]`–`[L3]` | Mamba 系の学習不要／校正外挿（LongBench-E 8.37%→17.33%、MambaExtend 32× 外挿）。 |
| **Kimi Linear (KDA)** / **DeltaProduct** / **MesaNet** / **RWKV-7** / **Kaczmarz Linear Attention** / **SWGDN** | 2025–2026 | https://arxiv.org/abs/2510.26692 / https://arxiv.org/abs/2502.10297 / https://arxiv.org/abs/2506.05233 / https://arxiv.org/abs/2503.14456 / https://arxiv.org/abs/2605.08587 / https://arxiv.org/abs/2611.33257 | `[L3]` | 次世代線形注意のチャネル別対角ゲート、多段 Householder、キーノルム正規化ステップサイズ等の理論基盤。 |
| **Opal: On-Policy Attention Linearization** | arXiv:2609.31947, Sep 2026 | https://arxiv.org/html/2609.31947v1 | `[L3]` | GDN+Attention の Off-Policy 蒸留は自己生成時の $S_t$ 誤差蓄積で崩壊；On-Policy 蒸留で NIAH 100% 回復。 |
| **Pimba** / **Harmonia** (BFP/MX) | Jul 2025 / Feb 2026 | https://arxiv.org/abs/2507.10178 / https://arxiv.org/abs/2602.04595 | `[L2]` (HW 前提) | SSM 状態への MX/BFP 適用（`sm_70` ネイティブ命令なし）。 |
| **OSS カーネル参照 (`fla` / `vLLM` / `SGLang` / `llama.cpp`)** | OSS コミュニティ | https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/solve_tril.py / https://github.com/fla-org/flash-linear-attention/issues/1594 / https://github.com/fla-org/flash-linear-attention/issues/913 | `[L0]`–`[L2]` | `FLA_TRIL_PRECISION=ieee` 強制、`g=None` 不安定性、vLLM `--mamba-ssm-cache-dtype float32` 推奨、llama.cpp FP16 蓄積非単調劣化。 |

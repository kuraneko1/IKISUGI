# DeepResearch Track 6 (DR-6): `Qwen3.8-27B-QSA-MLA-B4` 単機 V100 32GB・1M コンテキスト向け「モデル大改修・重量級アーキテクチャアップグレード」包括調査レポート

- **調査日**: 2026-12-02
- **担当**: Research Sub-Agent (Gemini 4 Neon High) ＋ 並列子エージェント 2 名（Gemini 4 Hydrogen High: 2024–2026 ライブ文献サーベイ / V100 32GB 1M VRAM・ROI 敵対的監査）
- **対象システム**: `Qwen3.8-27B-QSA-MLA-B4`（全 64 層 = 48 GDN 線形注意層 ＋ 16 QSA v2 Sparse-MLA 層 `il ∈ {3, 7, 11, ..., 63}` ＋ ネイティブ MTP `blk.64`）、推論ターゲットは **単機 Tesla V100 32GB (`sm_70`, 実効 ~31.73 GiB, HBM2 ~900 GB/s, FP16 Tensor Core / INT8 `dp4a`, FP8/BF16 Tensor Core 非搭載, SMEM 上限 `98,304 B/block`)** での **1M (`1,048,576`) コンテキスト常駐推論**。
- **分類タグ定義（全手法へ付与）**:
  - `[L0: 完全追加学習なし]` — 重み更新・キャリブレーションなし（推論時デコーディング・スケジューリング・ランタイム制御）
  - `[L1: キャリブレーションのみ]` — 勾配降下／逆伝播なし（活性化統計・SVD/RRR・Fisher/Hessian 重み手術・ヘッド/層プロファイリング）
  - `[L2: エンジン大改修]` — `IKISUGI` / CUDA カーネル・メモリ管理・グラフ構造の大幅改修
  - `[L3: モデル大改修]` — 逆伝播を伴う蒸留・LoRA・QAT・アーキテクチャ変更・ドラフター学習

---

## 1. エグゼクティブサマリーと現状ベースライン棚卸し（既実装との非重複マッピング）

### 1.1 結論（5 行要約）
1. **最大の精度ボトルネックは「MLA 潜在量子化 (`Q4_0`)」ではなく「16K 限定・バックボーン凍結で学習された QSA v2 Indexer の 128K〜1M 選択劣化（`-12/240 = -5.0 pt`）」と「V 側 65–75% を占める中深層（`L27/35/43/47/51/63`）の表現容量＋48 層 GDN 再帰状態 $S_t$ の長期ドリフト」にある。**
2. **8 ペア CLA による KV 半減 → `r=512 + Q8_0 c_kv + FP16 k_rope` 化は「数学的・精度的に二重の罠（Negative-ROI Trap）」**:
   - バイト計算上 `(544 + 512 + 16) × 8 = 8,576 B/tok = 8.375 GiB` となり、現行 B4 (`7.875 GiB`) より **逆に `+0.500 GiB` 増加**する。
   - QSA 16 層は間に **3 層の GDN + 3 層の FFN（計 6 非線形変換）** を挟んで 4 層おきに配置されており、Step-0 で `L51→L55` CLA は出力 MSE が **`0.334`（非共有 MLA `0.0258` の 13 倍）** に崩壊した。一方で B4 の `Q4_0→Q8_0 c_kv` の実測差は **`-0.00096 nat`**、`k_rope Q8_0→FP16` の差は **`~0.00013–0.00025 nat`** に過ぎず、高々 `0.0012 nat` の量子化利得のために `+0.03–0.10 nat` の層間表現崩壊を買う逆転取引となる。
3. **最高 ROI のモデル大改修 Top-3**:
   - **#1 `[L3]`＋`[L2]`**: **Prefix-Cached 128K–512K Long-Context Indexer ＋ MLA 結合 Tail-FT（DeepSeek-V3.2 DSA Stage 1+2 / SeerAttention-R 流）＋ 層別非均一 `kQsaTopBlocks`（`0.000 GiB` KV 増）** — 128K 構造化検索の `-5.0 pt` 欠損と 1M 域の `0.195%`（`512/262,144` ブロック）選択崩壊を根治。
   - **#2 `[L1]`＋`[L3]`**: **ピンポイント `r=512` 増強（`L27, 31, 43, 47` の 4 層のみ、`+0.352 GiB`、カーネル変更ゼロ）＋ Output-Aware / Hessian 重み付き SVD（`||W_Q||`/`||W_O||` で V 側 65–75% 残差を直撃）＋ `Opal` On-Policy 自己蒸留（GDN 48 層 $S_t$ ドリフト根治）**。
   - **#3 `[L2]`＋`[L3]`**: **EAGLE-3 3 層特徴融合（`[L15, L35, L63] → inj_proj`, `+28.1 MiB` Q4_K, `0 B` KV）＋ DFly2 Phase 6（5 層 `Track B` + `SpecOPD` + `wakeup_dead_gates`）＋ `blk.64` MTP ウィンドウ化（`W=4096`, `-2.12 GiB`）または L63 Index-Share Sparse MTP** — 実充填 64K〜1M での密 MTP スキャン崖（`3.78 ms @ 64K` → `~60 ms @ 1M`）を解消し、1M 実充填でも `50–60+ tok/s` を維持。
4. **`r=512` SMEM 壁突破の切り札 (`[L2]`＋`[L3]`)**: Volta `sm_70` の WMMA カーネルは `mla_flash_wmma_smem_bytes<R>() = 112·R + 36,288` のため `R=512`（`93,632 B ≤ 98,304 B`）がハード上限であり `R=640` は溢れる。そこで **均一 `r=512`（`+1.125 GiB`）と同じ VRAM 予算で、`L35`（KL 回復 `+0.00226`）と `L63`（Top-1 回復 `+0.74 pt`）の 2 層だけを Full GQA-4 `Q4_0` に戻す「Hybrid MLA + Full-GQA」** を採れば、均一 `r=512` では触れられない既 `r=512` ボトルネック層を直接解放できる。
5. **推論時精度スケーリング (`[L0]`)**: `DoLa` は `248K lm_head` 射影コスト（`1.7 ms/層`）・投機 Verify 破壊・GDN 対比アーティファクトにより**不採用**。一方、1M プレフィックス共有の **Shared-Prefix `Best-of-N` / Self-Consistency（`N=4` で追加 VRAM わずか `~373 MiB`）＋ `STAND`（ゼロ VRAM N-gram ドラフト）＋ `CAD`（コンテキストなし側が $O(1)$ KV のため 1M でほぼ無料）** は V100 32GB で実用圏内。

### 1.2 既存リポジトリの既実装・既提案マッピング（重複排除の根拠）

| リポジトリ / ブランチ | 既実装・既確定の内容（本調査で重複提案しない） | 残存する構造的ギャップ（DR-6 が解決すべき対象） |
|---|---|---|
| [`qsa-mla` `main`](file:///home/ryu/projects/qsa-mla/docs/FINDINGS.md#L296-L376) (`Phase B4`) | 非均一ランク `alloc_5_6_5_keep59`（`256×5 / 384×6 / 512×5`, avg 384, `1M=7.875 GiB`）、Cholesky-Whitened Balanced RRR ([svd_init.py:79-144](file:///home/ryu/projects/qsa-mla/src/qsa_mla/svd_init.py#L79-L144))、Exact 256-dim KNorm ([mla_layer.py:170-178](file:///home/ryu/projects/qsa-mla/src/qsa_mla/mla_layer.py#L170-L178))、共有直交回転 $R$、8 層 `o_proj` LoRA `Q8_0` マージ、80% FKL / 20% RKL + 25% 勾配比中間 MSE。封印 `test100`: **`Macro KL=0.02761 / Top-1=92.80%`**（`Q4_0` 追加ロス `+0.00096 nat`）。 | ① 学習は全て **$\le 2\text{K}$ 教師強制（Off-Policy）** のみ → 48 GDN 状態 $S_t$ の長期自己生成ドリフト未対処。<br>② 残差の **65–75% が V 側**（[swapback_b4_dev50.json:39-43](file:///home/ryu/projects/qsa-mla/results/phase_b4/swapback_b4_dev50.json#L39-L43)）。<br>③ `recall` ドメイン Top-1 が `87.36%`（`q8_0` 時 `89.04%`）と相対的に低い。 |
| `qsa-mla` `design/mla-accuracy-v5-options` (`PR #10`) | `Track 2-min`（均一 `r=512`, `9.00 GiB`）、中間 `r=448`、`Track 3′`（`r=512 + k_rope 4-bit`, `7.00 GiB`）、`o_proj LoRA × 16`、WSD 600 step、`IQ4_NL` 評価。`R=640/768`（SMEM 超過）と素朴 `dr=2/1`（MSE 2.1–9.4× 悪化）を除外済み。 | 既 `r=512` 層（`L35`, `L51`, `L63`）のボトルネックを超える設計（Hybrid Full-GQA 保持 / Output-Aware SVD / `Opal`）および 128K–1M Indexer 結合蒸留が未網羅。 |
| [`IKISUGI-phase0`](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/README.md) (`9bd6b5e`, `f16e199`, `77b4295`) | Phase 0（`Gemm::init` `+2.202 GiB` 回収、MTP KV 量子化 `Q8_0/Q4_0`、Flash-Decode、GDN FP16+SR 基盤）および **FoRE 2 枝ツリー投機（`1a/1b/2a/2a-mtp`）** を実装済み。1M 確保 `FoRE 1b`: `61.22 tok/s`（`tau=2.783`）、32K Greedy `61.66 tok/s`。 | **64K 実充填で密 MTP スキャン（`3.78–3.90 ms/step`）により `FoRE 1b` が `41.93 tok/s` へ失速**（`DFly2 p5` 単体 `50.73 tok/s` に逆転）。1M 実充填では密 MTP が ~60 ms 級となり破綻。 |
| [`qsa-indexer-forge`](file:///home/ryu/projects/qsa-indexer-forge/docs/evaluation.md) | 52.4M params FP32 Indexer を **16K 文脈のみ・バックボーン完全凍結**で蒸留（Text 600 step + MM2 300 step）。16K capture `0.9353`。 | DeepSeek-V3.2 Stage 2（バックボーン解凍疎学習）未実施。64K で Oracle 比 `-9.1 pt`（`73.8% vs 82.9%`）、128K 構造化検索で Dense `227/240` vs QSA `215/240`（**`-5.0 pt`**）。1M (`0.195%` 選択) 未検証。 |
| [`qsa-dfly2`](file:///home/ryu/projects/qsa-dfly2/docs/PHASE6_ARCH_ENGINE_PLAN.md) (`Phase 6`) | Track A（3 層互換 + `wakeup_dead_gates` + Muon + E2E-TV）vs Track B（5 層 `[47,51,55,59,63]` + `gamma=6` + `causal_attn` + `AcceptRatePredictor`）＋ `48K v2` 語彙を設計済み。 | **EAGLE-3 式の低・中・高層（例 `[L15, L35, L63]`）マルチレイヤ特徴融合**が未導入、かつ `DFly2-Q4_K` の `make_qkx2` / imatrix 量子化・FoRE 可変長可視プレフィックス学習（`PR #11 v2.2`）がこれから。 |

---

## 2. 単機 V100 32GB (`sm_70`) 1M コンテキスト統一 VRAM 台帳 & ハード制約

### 2.1 実測ベースラインとエンジンログの注意点
- **V100 32GB 実効 VRAM**: `31.73 GiB`（`32,491 MiB`）。`1M = 1,048,576 = 2^{20}` トークンゆえ、**`X B/tok` は厳密に `X MiB = X / 1024 GiB`** となる。
- **B4 Plain ベースライン（`ctx=1,048,576`, `chunk=512`, Phase 0 `Gemm::init` `+2.202 GiB` 回収後）**:
  - 27B 本体 GGUF 重み（MTP なし）: `14.63 GiB`
  - B4 MLA KV キャッシュ（16 層計 `8,064 B/tok`）: **`7.875 GiB`**
    - `c_kv` (`Q4_0`, `5×144 + 6×216 + 5×288`): `3,456 B/tok`（`3.375 GiB`, 42.9%）
    - `k_rope` (`dr=4` × 64 次元 `Q8_0`, `16×272`): **`4,352 B/tok`（`4.250 GiB`, 54.0%）**
    - `inv_rms` (`4×F32`, `16×16`): `256 B/tok`（`0.250 GiB`, 3.2%）
  - QSA v2 Indexer（`idx_pooled` `1.00 GiB` + `idx_scores` `chunk=512` `0.50 GiB` + `idx_k_pre` リング `16 MiB`）+ 48 層 GDN 状態（`72.0 MiB` FP16）+ ワークスペース／CUDA コンテキスト（`~1.53 GiB`）= 計 `25.61 GiB` 使用 → **実効空き VRAM = `6.12 GiB`**（[qsa27b_engine.cu:796-821](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L796-L821)）。
- **ログ読み取りの罠（実コード監査で発覚）**: [qsa27b_engine.cu:3539-3551](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L3539-L3551) の `eng.init()` は **`dfly2.load()` より前に** 空き VRAM を出力する。そのため `05_bench_32k_64k_1m_p5.txt` に表示された `5.72 GiB`（`DFly2_p5_Q8`）・`3.23 GiB`（`FoRE_1b`）は `DFly2-Q8`（`1.425 GiB`）ロード前であり、**実際のロード後空き VRAM はそれぞれ `4.30 GiB`・`1.81 GiB`** である。
- **常駐オプションの 1M フットプリント**:
  - `48K v2` ドラフト語彙: **`0.374 GiB`**（`Q4_0 draft_head 132.1 MiB + Q8_0 gpu_embd 249.7 MiB + map 1.1 MiB`, [qsa27b_engine.cu:465-510](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L465-L510)）。`32K` は `0.255 GiB`。
  - `DFly2` 3 層（`[51, 55, 59]`, `1,405.1M` params）: **`Q4_K = 0.737 GiB`**（スクラッチ込み `~0.752 GiB`）、`Q8_0 = 1.390 GiB`（計 `1.425 GiB`, [dfly2_drafter.cuh:441-548](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/dfly2_drafter.cuh#L441-L548)）。
  - `DFly2` 5 層（Track B `[47, 51, 55, 59, 63]`）: `+744.5M` params → **`Q4_K = 1.127 GiB`**（`+0.390 GiB`, KV 増ゼロ）。
  - `FoRE MTP (blk.64)`: 重み＋バッファ `~0.36 GiB` ＋ 1 層密 KV（**`Q8_0/Q8_0 = 2.125 GiB`**, **`Q4_0/Q4_0 = 1.125 GiB`**, `FP16 = 4.000 GiB`, **ウィンドウ `W=4096` Q8_0 = `0.008 GiB` (`8.5 MiB`)**）。

### 2.2 候補構成別 1M VRAM 収支表（`ctx = 1,048,576`, `chunk = 512`, Phase 0 回収後）

| モデル / 改修構成 (`ctx = 1M`) | ターゲット KV (GiB) | B4 比 ΔKV (GiB) | Plain 空き (GiB) | +DFly2-Q4K +48Kv2 空き (GiB) | +FoRE MTP Q8/Q8 空き (GiB) | +FoRE MTP Q4/Q4 空き (GiB) | +FoRE Windowed MTP (`W=4K`) 空き | Volta `sm_70` 実装・採否判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **B4 ベースライン** (`alloc_5_6_5_keep59`, Q4/Q8) | **7.875** | `0.000` | **6.12** | **5.01** | **2.52** | **3.52** | **4.64** | 稼働中（基準点） |
| **B4 + 4 層ピンポイント `r=512`** (`L27,31,43,47 → 512`) | **8.227** | `+0.352` | **5.77** | **4.66** | **2.17** | **3.17** | **4.29** | **カーネル改修ゼロ**・最有力 |
| **B4 + 4 層 `c_kv` Q8_0** (`L27,35,47,63`) | **8.688** | `+0.813` | **5.31** | **4.20** | **1.71** | **2.71** | **3.83** | 低 ROI（理論上限 `<0.0005 nat`） |
| **均一 `r=512`** (`16L`, Q4/Q8, PR #10 Track 2-min) | **9.000** | `+1.125` | **5.00** | **3.88** | **1.40** | **2.40** | **3.51** | 成立（`SMEM 93,632 B <= 98,304 B`） |
| **Hybrid Full-GQA `Q4_0/Q4_0`** (`L35 + L63` を GQA 復元) | **9.000** | `+1.125` | **5.00** | **3.88** | **1.40** | **2.40** | **3.51** | 均一 `r=512` と**同容量**で SMEM 壁突破（要 `ly.is_mla` 分岐） |
| **Hybrid Full-GQA `Q8_0/Q4_0`** (`L35 + L63` K=Q8, V=Q4) | **10.000** | `+2.125` | **4.00** | **2.88** | **0.40** | **1.40** | **2.51** | RoPE 無劣化版 Hybrid（Windowed MTP 併用で余裕） |
| **8 ペア CLA `r=512` (`Q8 c_kv` + `FP16 k_rope`)** | **8.375** | **`+0.500`** | **5.62** | **4.51** | **2.02** | **3.02** | **4.14** | **完全な罠**（B4 より **+0.5 GiB 肥大**＋精度崩壊） |
| **8 ペア CLA `r=512` (`Q8 c_kv` + `Q8 k_rope`)** | **6.500** | `-1.375` | **7.50** | **6.38** | **3.90** | **4.90** | **6.01** | **不採用**（4 層 GDN 間隔で表現崩壊） |
| **8 ペア CLA `r=512` (`Q4 c_kv` + `Q8 k_rope`)** | **4.500** | `-3.375` | **9.50** | **8.38** | **5.90** | **6.90** | **8.01** | **不採用**（負の精度 ROI） |
| **KVPath-Residual** (`8×512 + 8×Δ128`, 共有 `k_rope`) | **5.063** | `-2.813` | **8.93** | **7.82** | **5.34** | **6.34** | **7.45** | 4 層跨ぎ `k_rope` 共有が位相を破壊 |
| **B4 + `k_rope` Q4_0** (`144 B/層`, Track 3′ 相当) | **5.875** | `-2.000` | **8.12** | **7.01** | **4.52** | **5.52** | **6.64** | 1M YaRN での 32-elem ブロック周波数混在要検証 |
| **B4 + 5 層 DFly2 Track B (`Q4_K`) + EAGLE-3 融合** | **7.875** | `+0.418` wt | N/A | **4.59** | **2.10** | **3.10** | **4.22** | `+797M` params（`+428 MiB` Q4_K, `0 B` KV） |
| **B4 + 17 層目 QSA 化（GDN 1 層を MLA 変換）** | **8.430** | `+0.555` | **5.57** | **4.45** | **1.97** | **2.97** | **4.09** | **不採用**（`+0.492G` KV + `+0.0625G` idx, 学習難） |

> **補足**: 48 層 GDN 状態 `S_t` を FP16 (`72.0 MiB`) → **FP32 (`144.0 MiB`)** にしても **`+0.070 GiB`** のみであり、同時に `inv_rms` を F32 (`256 MiB`) → **F16 (`128 MiB`)** へ落とせば **`-0.055 GiB` の純減**で GDN 状態の長時間精度を完全保護できる。なお `DFly2-Q8` を使う場合は表の `+DFly2-Q4K` 列から `-0.69 GiB` 差し引く。

### 2.3 Volta `sm_70` の絶対ハード制約
- **WMMA Shared Memory 天井**: [qsa27b_kernels.cuh:3784-3793](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L3784-L3793) の `mla_flash_wmma_smem_bytes<R>() = 112 * R + 36,288` により、`R=512` は `93,632 B ≤ 98,304 B` で収まるが、**`R=640` (`107,968 B`) や `R=768` (`122,304 B`) は物理的に SMEM 超過**する。1 層でも `{256, 384, 512}`（または拡張ラダー `{192, 256, 320, 384, 448, 512}`）から外れると `all_wmma_ranks=false` となり `mla_pacc` が `+0.94–1.125 GiB` 膨張して 1M で OOM する。
- **FP8 / BF16 Tensor Core 非搭載**: DeepSeek-V3.2 の FP8 Lightning Indexer や Hopper FlashMLA/TMA は利用不可。すべての高速化は **FP16 HMMA Tensor Core** または **INT8 `dp4a`（62.8 TOPS）** ＋ **HBM2 900 GB/s 帯域削減** へ落とし込む必要がある。

---

## 3. 5 大領域の深掘り技術調査と敵対的 ROI 検証

### 3.1 層間 KV / 潜在共有（CLA / YOCO / CLSA / MiniCache / KVSharer / MLKV / LCKV / xKV / KVPath）

#### 先行研究カタログ（一次 URL 検証済み）
1. **CLA** (*Brandon et al., NeurIPS 2024*, [arXiv:2405.12981](https://arxiv.org/abs/2405.12981)) — `[L3: モデル大改修]`
   - 隣接 2〜4 層で KV 射影とキャッシュを完全共有し、MQA 比でさらに 2×〜4× 圧縮（3B ゼロから学習で `CLA_2` は PPL 9.34 vs 9.52）。
2. **YOCO** (*Sun et al., Microsoft Research 2024*, [arXiv:2405.05254](https://arxiv.org/abs/2405.05254)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - 前半 Self-Decoder で KV を 1 層分だけ生成・キャッシュし、後半 Cross-Decoder が全層クロスアテンション参照（1M スケール対応だが事前学習前提）。
3. **CLSA (*You Only Index Once*)** (*Sun et al., MSRA, June 2026*, [arXiv:2606.06467](https://arxiv.org/abs/2606.06467)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - YOCO を疎アテンションへ拡張し、KV だけでなく **Top-$k$ ルーティングインデックスも層間共有**。128K でデコード **7.6×**・スループット **17.1×** 高速化。
4. **MiniCache** (*Liu et al., 2024*, [arXiv:2405.14366](https://arxiv.org/abs/2405.14366)) — `[L0: 完全追加学習なし]`（任意 `[L1]` 閾値校正）
   - 中深層 KV の方向とノルムを分離し、方向のみ SLERP 補間して隣接層を統合（4-bit 併用で最大 5.02× 圧縮・メモリ 41% 削減）。
5. **KVSharer** (*Yang et al., 2024*, [arXiv:2410.18517](https://arxiv.org/abs/2410.18517)) — `[L1: キャリブレーションのみ]`
   - 類似層ではなく**逆説的に「非類似な層ペア」の KV を共有**する方が表現崩壊を防げることを発見（学習なし、KV 計算 30% 削減・≥1.3× 高速化）。
6. **MLKV** (*Zuhri et al., 2024*, [arXiv:2406.09297](https://arxiv.org/abs/2406.09297)) — `[L3: モデル大改修]` / **LCKV** (*Wu & Tu, ACL 2024*, [arXiv:2405.10637](https://arxiv.org/abs/2405.10637)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - MLKV は 2 層共有で MQA 比 2×（最大 6×、Pythia-160M アップトレイン）、LCKV は最上層等の少数層のみキャッシュし最大 26× スループットだが大規模再学習が必須。
7. **xKV** (*Chang et al., ICML 2025*, [arXiv:2503.18893](https://arxiv.org/abs/2503.18893)) — `[L1: キャリブレーションのみ]`＋`[L2: エンジン大改修]`
   - 複数層の KV を **Aligned SVD** で共通の層間低ランク部分空間へ統合し、Selective Reconstruction（`xKV-SR`）または CPU オフロード（`xK-SR`）で復元。**DeepSeek-Coder-V2 の MLA 上で追加 3× 圧縮・無劣化**を実証、Llama-3.1/Qwen2.5 で最大 **8× 圧縮（RULER 低下 2–3 pt 以内）**。
8. **KVPath-Residual** (*2026/11*, [arXiv:2611.16072](https://arxiv.org/html/2611.16072v1)) / **KV-Kaizen** (*2026/09*, [alphaXiv:2609.37988](https://www.alphaxiv.org/abs/2609.37988)) — `[L3: モデル大改修]`
   - KV-Kaizen は同一 4× 予算で **Depth 共有 (CLA) 単独が `0.396` へ崩壊する一方、Rank × Precision (MLA + 4-bit) は未圧縮 `0.679` に一致**することを証明。KVPath は完全共有の代わりに低次元デルタ $\Delta c_{KV}$ を加算して MLA をさらに 55% 削減。

#### 敵対的監査 Verdict（なぜ「CLA → `r=512 + Q8 c_kv + FP16 k_rope`」は不採用か）
1. **VRAM 収支の逆転**: 現行 B4 は平均 `504 B/層 × 16 = 7.875 GiB`。これを 8 ペア CLA にして `r=512 Q8_0 c_kv` (`544 B`) ＋ `FP16 k_rope` (`512 B`) ＋ `F32 inv_rms` (`16 B`) に引き上げると、1 層あたり `1,072 B`（**2.13×**）となり、層数を半減（`×8`）しても **`8,576 B/tok = 8.375 GiB`（B4 比 `+0.500 GiB` 増）** と逆にメモリが増える。`k_rope` を `Q8_0` (`272 B`) に留めても `6.500 GiB`（`-1.375 GiB`）しか浮かない。
2. **「3 層 GDN + 3 層 FFN 間隔」による層間非連続性**: 標準 Dense Transformer では隣接 Attention 層間は 1 層の FFN だけだが、`Qwen3.8-27B` の QSA 層（`L3, L7, ..., L63`）は **4 層間隔** であり、間に 3 回の GDN 再帰更新＋3 回の SwiGLU FFN が入る。実際、[`FINDINGS.md#f9`](file:///home/ryu/projects/qsa-mla/docs/FINDINGS.md#L81) で `CLA (L51 → L55)` の Step-0 出力 MSE は **`0.334`** に跳ね上がった（非共有 `MLA Q4_0` `0.0258` の **13 倍**）。また DFly2 の 3 層ペアリング `[L51, L55, L59]` の独立 KV 視点も失われる。
3. **量子化利得の上限が極小**: 封印 `test100` で `c_kv Q4_0 → Q8_0` の改善は **`-0.00096 nat`**（[sealed_test_b4_vs_baselines.json](file:///home/ryu/projects/qsa-mla/results/phase_b4/sealed_test_b4_vs_baselines.json)）、`k_rope Q8_0 → FP16` は **`~0.00013–0.00025 nat`**（`F12/F14`）。高々 `0.0012 nat` の量子化差を取り戻すために CLA の巨大な構造誤差（キャリブレーションのみなら `+0.05〜0.15 nat`、短期 LoRA 後でも `+0.02〜0.05 nat` 残存リスク）を背負うのは**明確に負の ROI** である。
4. **層間共有で唯一検討価値がある 2 手法**:
   - **`xKV`（`[L1]` キャリブレーションのみ）**: 1M を超える **2M〜4M 拡張やマルチバッチ（VRAM 枯渇領域）** に限っては、MLA 潜在上の Aligned SVD で `3×` 追加圧縮する `xKV`（＋CPU オフロード `xK-SR`）が唯一の合理解。ただし単機 1M（空き `4.6–6.1 GiB` あり）では不要。
   - **`CLSA` / `MLIPS` 式の「Top-$k$ ルーティング共有」（`[L0]`/`[L1]`＋`[L2]`）**: KV 自体は共有せず、浅層ペア（例 `L3→L7`, `L11→L15`）の **Indexer 選択結果または `idx_pooled` のみ共有**すれば精度劣化を最小化しつつ Indexer VRAM (`1.00 GiB`) と 1M スキャン遅延を削減可能（要 3 層 GDN 間隔でのインデックス重複率事前計測）。

---

### 3.2 層別非均一ランク・精度配分 & Hybrid Full-GQA 保持（Phase B5 PR #10 の先へ）

#### 先行研究カタログ（一次 URL 検証済み）
1. **Palu** (*Chang et al., ICLR 2025*, [arXiv:2407.21118](https://arxiv.org/abs/2407.21118)) — `[L1: キャリブレーションのみ]`＋`[L2: エンジン大改修]`
   - **Fisher 情報量**で層・グループごとの感度を定量化し、非均一低ランク配分＋低ビット量子化を協調設計（30–50% 無劣化圧縮、2-bit 併用で 91.25% 圧縮・量子化単独比 PPL 1.19 改善）。
2. **LoRC** (*Zhang et al., 2024*, [arXiv:2410.03111](https://arxiv.org/abs/2410.03111)) — `[L1: キャリブレーションのみ]`
   - 深度方向の誤差蓄積上界から導いた **Progressive Compression Schedule** により、再学習なしで最大 60% KV 圧縮。
3. **YouZhi** (*2026/06*, [arXiv:2606.05868](https://arxiv.org/abs/2606.05868)) — `[L1: キャリブレーションのみ]`＋`[L3: モデル大改修]` / **AdaRoPE** (*ICML 2026*, [arXiv:2607.19363](https://arxiv.org/abs/2607.19363)) — `[L3: モデル大改修]`
   - `YouZhi` は GQA→MLA 劣化の主因である Partial-RoPE を **層別適応 FreqFold** で圧縮し PPL 劣化を最大 35% 低減。`AdaRoPE` は深層低周波学習（AdaFreq）＋Query 側のみの長さ適応温度（AdaScale）で KV 増ゼロのまま 1M 域ソフトマックス希釈を緩和。

#### 敵対的監査 Verdict（PR #10 を超える 2 つのパレート最適解）
[swapback_b4_dev50.json](file:///home/ryu/projects/qsa-mla/results/phase_b4/swapback_b4_dev50.json) の全 16 層反実仮想データを精査すると、PR #10 が推す「均一 `r=512`（`+1.125 GiB` → `9.00 GiB`）」には明確な無駄がある。単独復元 KL 上位は **`L27(r256): +0.00251`, `L47(r384): +0.00243`, `L35(r512): +0.00226`, `L43(r384): +0.00214`, `L51(r512): +0.00197`, `L31(r384): +0.00165`, `L63(r512): +0.00121`（Top-1 `+0.74 pt` 突出）** であり、すでに `r=512` の `L35/L51/L63` は均一 `r=512` では 1 ビットも改善されない一方、浅層 `L3/7/11/15`（`r256`, 回復 `0.00062–0.00103`）へ `+0.56 GiB` を浪費している。

1. **パレート解 A — 4 層ピンポイント `r=512` 化 (`L27, 31, 43, 47 → 512`) [`[L1]`＋`[L3]`]**:
   - **VRAM 増**: わずか **`+0.352 GiB`**（`7.875 → 8.227 GiB`、均一 `r=512` の 31% のコスト）。`IKISUGI-b4` の既存層別ランクディスパッチが**コード変更ゼロ**でそのまま動く。
   - 特に `L27` は Phase 0 特異値エネルギーが `r256 (95.57%) → r512 (98.82%)` へ跳ね上がる最重要ボトルネックであり、4 層だけの局所再蒸留＋短期 E2E で均一 `r=512` の大半の利得を回収できる。
2. **パレート解 B — Hybrid Full-GQA 保持（`L35 + L63` の 2 層を Full GQA-4 に復元）[`[L2]`＋`[L3]`]**:
   - **Volta SMEM 壁（`R=512` 上限）を突破する唯一の設計**。Full GQA-4 `Q4_0/Q4_0` は `1,152 B/tok/層`（`1.125 GiB/層`）、現在の `r=512` MLA は `576 B/tok/層` なので、差額は **`+0.5625 GiB/層`**。すなわち **`L35`（KL 3 位）と `L63`（Top-1 圧倒的 1 位 `+0.74 pt`）の 2 層を Full GQA-4 `Q4_0/Q4_0` に戻しても `+1.125 GiB`（計 `9.000 GiB`）＝均一 `r=512` と完全同容量**である！（※K の RoPE 安全性を優先し `K=Q8_0, V=Q4_0`（`1,664 B/層`）とした場合は `+2.125 GiB` → `10.000 GiB` だが、Windowed MTP 併用なら `2.51 GiB` 空きで余裕収容。）
   - **必要改修**: [qsa27b_engine.cu:858](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L858) のモデル全体 `m->is_mla` フラグを **層別 `ly.is_mla`** へ拡張するだけ（QSA 用の Full GQA カーネル自体は同リポに既存！）。
3. **Exact KNorm & `k_rope` 圧縮の評価**:
   - `inv_rms` の `F32 → F16` 化（`-0.125 GiB`）は安全かつ即効性あり（`[L2]`）。
   - `k_rope`（現在 1M KV の **54.0% = `4.250 GiB`** を占有）の `Q8_0 → Q4_0` 化は `-2.000 GiB` 浮くが、`32` 要素ブロック内で低周波・高周波 RoPE ペアが混在するため、**4× YaRN 適用下の 1M NIAH で位相誤差が顕在化するリスク**が高い。圧縮する場合は `YouZhi` の周波数グループ化 FreqFold または `IQ4_NL` 非線形コードブックを 128K–1M NIAH ゲート付きで検証すべき（現状 `5.01 GiB` 空きがあるため優先度は中〜低）。
   - **層別 `c_kv Q8_0` 化（例 `L27/35/47/63`）は低 ROI**: `+0.813 GiB` 消費して理論上限 `< 0.0005 nat`（`< 0.0006 nat/GiB`）。却下推奨。

---

### 3.3 MHA2MLA / TransMLA / Whitened Joint-SVD / 回転量子化・回復レシピ

#### 先行研究カタログ（一次 URL 検証済み）
1. **MHA2MLA** (*Ji et al., ACL 2025*, [arXiv:2502.14837](https://arxiv.org/abs/2502.14837)) — `[L3: モデル大改修]`
   - Partial-RoPE（寄与の小さい RoPE 次元を除去）＋ Joint KV SVD により、元事前学習トークンの **0.3–0.6%** の継続学習で KV 92.19% 削減（4-bit HQQ 互換）。
2. **TransMLA** (*Meng et al., NeurIPS 2025*, [arXiv:2502.07864](https://arxiv.org/abs/2502.07864)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - **RoRoPE**（直交回転による RoPE 集約）＋ **FreqFold** ＋ **Balanced KV-SVD (BK-SVD)** で 93% KV 圧縮、~6B トークンで元精度回復（Hopper FlashMLA 最大 10.6×）。
3. **MLAfication** (*Wang et al., Oct 2026*, [arXiv:2610.17202](https://arxiv.org/abs/2610.17202)) — `[L1: キャリブレーションのみ]`＋`[L3: モデル大改修]`
   - Qwen3 系 **QKNorm** 問題を Calibrated KNorm で解決＋Activation-aware SVD＋QKV-only PEFT。Qwen3-30B-A3B + 4-bit KV で **94.73% 削減・5.35× スループット**。
4. **ASVD / SVD-LLM / SVD-LLM V2** (*Yuan et al.*, [arXiv:2312.05821](https://arxiv.org/abs/2312.05821); *Wang et al., ICLR 2025*, [arXiv:2403.07378](https://arxiv.org/abs/2403.07378); *NAACL 2025*, [arXiv:2503.12340](https://arxiv.org/abs/2503.12340)) — `[L1: キャリブレーションのみ]`
   - Cholesky データ白色化による切捨て誤差直接最小化（SVD-LLM）＋理論損失に基づく層別非均一圧縮率配分（SVD-LLM V2、PPL 誤差 10–35% 削減）。
5. **GQLA / TransGQLA** (*2026/05*, [arXiv:2605.15250](https://arxiv.org/abs/2605.15250)) — `[L1: キャリブレーションのみ]`
   - **Hessian-Weighted PCA** 初期化でゼロショット PPL 衝撃を TransMLA 比 **28% 削減**。
6. **FlagRot** (*2026/11*, [arXiv:2611.03992](https://arxiv.org/abs/2611.03992)) / **RoLaQ** (*2026/10*, [arXiv:2610.20686](https://arxiv.org/abs/2610.20686)) / **OptR** (*2026/08*, [arXiv:2608.02691](https://arxiv.org/abs/2608.02691)) / **AscMLA** (*2026/11*, [arXiv:2611.26106](https://arxiv.org/html/2611.26106v1)) — `[L1: キャリブレーションのみ]`
   - `FlagRot` は `Qwen3.8-27B` 実測あり（無条件 Hadamard が逆に KL 悪化する罠を指摘、符号ビット埋め込み選択回転）。`OptR` は `o_proj` 後出力誤差を K/V に分解して Cayley 直交回転を校正。`AscMLA` は共有 4-bit `c_kv` で K と V の非対称スケーリングを分離。
7. **Opal: On-Policy Attention Linearization** (*2026/09*, [arXiv:2609.31947](https://arxiv.org/html/2609.31947v1)) — `[L3: モデル大改修]`
   - GDN＋Attention ハイブリッドで **Off-Policy（教師強制）蒸留だけを行うと、長文自己生成時に微小誤差が GDN 再帰状態 $S_t$ へ蓄積して崩壊**することを解明。生徒の自己生成軌跡に凍結教師のロジットを採点する **On-Policy 自己蒸留** で NIAH 100%・数学 83–93% 回復。

#### 敵対的監査 Verdict（`qsa-mla` はすでに線形 MLA 利得の ~90% を回収済み — 真に未踏の 2 手のみ実行）
- **既実装（重複禁止）**: `qsa-mla` はすでに Cholesky 白色化 Balanced RRR（SVD-LLM V2 相当）、2×2 SO(2) RoPE 位相整列（`dr=4` で無損失バイパス）、Exact KNorm、共有直交回転 $R$ 吸収、8 層 `o_proj` LoRA `Q8_0` マージ、80/20 FKL+RKL＋中間出力 MSE を実装済みである。
- **`FlagRot` / `OptR` の `c_kv` 適用は天井が低い（罠）**: B4 封印 `test100` で `Q4_0` と `Q8_0` の差はわずか **`0.00096 nat`** しかないため、どんな高度な `c_kv` 回転最適化を投入しても理論改善上限は `< 0.001 nat` に張り付く（投資対効果が見合わない。`FlagRot` を使うなら `k_rope Q4_0` または重み量子化へ使うべき）。
- **真に未踏かつ高 ROI な 2 つの手術**:
  1. **Output-Aware / Hessian 重み付き Joint-SVD (`[L1: キャリブレーションのみ]` → `[L3]` 初期値強化)**:
     - B4 で単純な `v_weight=2.0` が失敗したのは全 V 次元を一律拡大して K スコアを壊したため（[`FINDINGS.md#f16-2`](file:///home/ryu/projects/qsa-mla/docs/FINDINGS.md#L314-L321)）。代わりに **[K_nope; V] の各ヘッド・チャネルを `||W_{Q,h}||`（Attention スコア感度）および `||W_{O}[:, h]||`（出力残差ストリーム感度、`o_proj` の列ノルム / Hessian 対角）で重み付けした Cholesky-Whitened RRR** を行えば、V 側 65–75% 支配の誤差をゼロ学習コスト（2×V100 で ~2 時間）で直撃できる（期待 KL 改善 `-0.001〜-0.003 nat`）。
  2. **`Opal` On-Policy 自己蒸留 (`[L3: モデル大改修]`)**:
     - B4 の `train_phase2_b4.py` は全 300 step が `<= 2K` の Off-Policy 教師強制のみであり、**48 層 GDN 再帰状態 $S_t$ への誤差蓄積**を一切訓練していない。生徒モデルに `512–2K`（または 8K–16K）の自己生成軌跡（コード・`<think>` 推論・針探し）をロールアウトさせ、凍結 FP16 教師のロジットで Reverse/Forward KL 採点する **`R1→R2→R3` 3 段階チェックポイント回復**（`R1`: Output-Aware SVD + 4 層 `r=512` 局所 QAT → `R2`: `o_proj×16` LoRA + WSD E2E KL → `R3`: `Opal` On-Policy 自己蒸留、2×V100 で ~12–20 GPUh / 1×B200 で ~1.5h）が、実戦コーディング・長文 `<think>`・DFly2 受理率を一挙に引き上げる本命レシピとなる。
     - ※ `q_proj` 解放は B3 (`F15-6`) で「imatrix なし再量子化ノイズ `0.0016` が ΔQ の 2.4 倍」と判明済みのため、実行する場合は必ず **Q8_0 昇格（`o_proj×16` と同方式）または imatrix 付き再量子化** を必須条件とする。

---

### 3.4 Indexer 蒸留 & ハイブリッド層手術（`-12/240` Recall 回復と 1M 外挿）

#### 先行研究カタログ（一次 URL 検証済み）
1. **DeepSeek-V3.2 DSA** (*DeepSeek-AI, Dec 2025*, [arXiv:2512.02556](https://arxiv.org/abs/2512.02556)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - **2 段階 DSA 学習**: ① **Dense Warm-up Stage**（バックボーン凍結、128K × 1,000 step ≈ 2.1B トークン、L1 正規化 Dense 注意質量に対する KL 損失で Lightning Indexer のみ学習）→ ② **Sparse Training Stage**（全モデル解凍し実 Top-$k$ 疎選択下で適合学習）。
2. **NSA (*Native Sparse Attention*)** (*Yuan et al., ACL 2025*, [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - 「粗圧縮グローバル枝＋Top-$k$ 選択枝＋局所スライディング窓枝」の 3 枝構造（64K で Full Attention 超え＋最大 11.6× デコード高速化）。
3. **SeerAttention / SeerAttention-R** (*Gao et al., 2024/2025*, [arXiv:2410.13276](https://arxiv.org/abs/2410.13276), [arXiv:2506.08889](https://arxiv.org/abs/2506.08889)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - バックボーン凍結のまま学習可能なプーリング **Attention Gate** を自己蒸留（`SeerAttention-R` は長文推論デコード向けに Query プーリングを廃止、4K 予算で AIME 無劣化・90% 疎で 9× 高速化）。
4. **訓練不要・キャリブレーション系疎検索＆オフロード**:
   - **DuoAttention** (*Xiao et al., 2024*, [arXiv:2410.10819](https://arxiv.org/abs/2410.10819)) — `[L1]`＋`[L2]`: Retrieval Head と Streaming Head を校正分離（GQA 1.67× 削減・A100 単機 3.3M。MLA では層粒度または Top-$k$ 計算予算配分へ応用）。
   - **Quest** ([arXiv:2406.10774](https://arxiv.org/abs/2406.10774)), **TidalDecode** (*ICLR 2025*, [arXiv:2410.05076](https://arxiv.org/abs/2410.05076)), **ArkVale** (*NeurIPS 2024*, [arXiv:2409.10668](https://arxiv.org/abs/2409.10668)), **InfLLM** ([arXiv:2402.04617](https://arxiv.org/abs/2402.04617)), **ESS** ([arXiv:2512.10576](https://arxiv.org/abs/2512.10576)) — `[L0]`＋`[L2]`: ページ単位 CPU-GPU 非同期リコールにより 2M+ や多バッチでも 32GB 制限を突破可能。
5. **GDN 長文外挿 & ハイブリッド層変換**:
   - **GDN** (*Yang et al., ICLR 2025*, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) & **$\text{FG}^2\text{-GDN}$** (*EMNLP 2026*, [arXiv:2604.19021](https://arxiv.org/abs/2604.19021)) — `[L3]`: スカラー更新率 $\beta_t$ をチャネル別ベクトル化し、長文マルチキー検索時の状態干渉を抑制。
   - **MiniMax-01 / M1** ([arXiv:2501.08313](https://arxiv.org/abs/2501.08313), [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)), **Jet-Nemotron (PostNAS)** (*NVIDIA/MIT, NeurIPS 2025*, [arXiv:2508.15884](https://arxiv.org/abs/2508.15884)), **Hymba** ([arXiv:2411.13676](https://arxiv.org/abs/2411.13676)), **LoLCATs** ([arXiv:2410.10254](https://arxiv.org/abs/2410.10254)), **MambaInLlama** ([arXiv:2408.15237](https://arxiv.org/abs/2408.15237)), **MOHAWK** ([arXiv:2408.10189](https://arxiv.org/abs/2408.10189)) — `[L3]`: FFN 凍結のまま 25% Full Attention（= 現行の 16/64 比率）を保持することが NIAH 維持のスイートスポットであることを裏付け。
   - **GDN 状態量子化群**（`qsa-mla` `SOURCES.md` S42–S48）: **Lost in Rounding** / **DAMP** ([arXiv:2608.27513](https://arxiv.org/abs/2608.27513)) / **When Dynamic Scaling Fails** ([arXiv:2610.15139](https://arxiv.org/abs/2610.15139)) — 動的 absmax スケーリング厳禁、初期 GDN 層（Layer 0 等）が劣化の 63–78% を占める、`FP16 + Stochastic Rounding` または `FP32` で長文減衰凍結を完全解消。

#### 敵対的監査 Verdict（DR-6 全体で最大の精度 ROI！）
1. **根本診断（1M 域の隠れた時限爆弾）**:
   - [`qsa-indexer-forge`](file:///home/ryu/projects/qsa-indexer-forge/README.md#L98-L114) の 52.4M Indexer は **16K 文脈（選択率 `12.5%`）・バックボーン完全凍結** でしか学習されておらず、DeepSeek-V3.2 の Stage 2（疎選択下でのバックボーン適合）は一度も実行されていない。
   - その結果、64K（選択率 `3.15%`）で既に Oracle 比 **`-9.1 pt`**（`73.8% vs 82.9%`）、128K（選択率 `1.56%`）の構造化検索で Dense `227/240` に対し **`215/240`（`-5.0 pt`）** へ低下している。**1M コンテキストでは `512 / 262,144` ブロック = 選択率 `0.195%`（16K 学習時の 64 倍過酷）＋ 4× YaRN 外挿**に直面する。ここを直さずに MLA の KL を `0.001 nat` 詰めても、RULER 1M は Indexer 取りこぼしで頭打ちになる。
2. **施策 4a — Prefix-Cached 128K–512K Long-Context Indexer ＋ MLA 結合 Tail-FT (`[L3: モデル大改修]`)**:
   - Artem0906 ([HF](https://huggingface.co/Artem0906/Qwen3.8-Flash-Next-hybrid-attention)) の Tail Fine-tuning と DeepSeek-V3.2 DSA Stage 1+2 を融合。**`128K–512K` のプレフィックス（YaRN 有効）を `torch.no_grad()` で 1 回 Prefill し、末尾 `1K–2K` トークンだけに Exact Dense Attention 教師分布と KL 損失＋疎選択下の MLA (`w_dkv/w_uk/w_uv` + `o_proj` LoRA) 勾配を流す**。
   - **計算コスト**: 2×V100 32GB では 54 GiB FP16 重みだけで長文活性が収まらないため **`1×A100 80GB / H100 / B200` で `10–25 GPUh`**（クラウドスポット ~$20–50）。**V100 推論 VRAM 増は厳密に `0.000 GiB`**、128K `-5.0 pt` 欠損と 1M 選択崩壊を一撃で解決する最大 ROI 施策。
3. **施策 4b — 層別非均一 `kQsaTopBlocks`（DuoAttention 的予算再配分）(`[L1: キャリブレーションのみ]`＋`[L2: エンジン大改修]`)**:
   - 総ブロック予算（`16 × 512 = 8,192` ブロック）を保存したまま、浅層 `L3, 7, 11, 15` を **`256` ブロック**へ削り、中深層リコール核（`L27, 35, 43, 47, 51` 等）へ **`768–1,024` ブロック**を振り向ける（`1` 日の C++ 改修: `kQsaTopBlocks` 定数 → 層別 `ly.top_blocks`、`0 B` KV 増、デコード総遅延ほぼ不変）。
4. **施策 4c — GDN 状態 `FP16+SR`（既着手 PR #9）または `FP32` 化＋減衰ゲート `>128K` 校正 (`[L2: エンジン大改修]` / `[L1: キャリブレーションのみ]`)**:
   - `FP16+SR`（VRAM 増 0）はすでに設計確定済みだが、1M の超長文思考で乱数丸め分散すら排除したい場合は **`S_t` を FP32 化（`+72 MiB`）＋ `inv_rms` F16 化（`-128 MiB`）= 純減 `-55 MiB`** が可能。さらに 48 層 GDN の減衰率 $g_t$ を 128K–1M コーパスで監査し、過速減衰／飽和ヘッドのみバイアス校正（`[L1]`）を行う。
5. **施策 4d — GDN ↔ QSA 層タイプ変換は不採用 (`[L3]` Negative ROI)**:
   - QSA 層を 1 層増やすだけで **`+0.555 GiB` @ 1M**（KV `+0.492 GiB` + `idx_pooled` `+0.0625 GiB`）消費し、`48×128` GDN 重みを `24×256` Attention へ蒸留するコストが莫大。現行 3:1（48 GDN : 16 QSA = 25% Full Attention）は MambaInLlama 等の知見とも合致する最適比率であり変更不要。

---

### 3.5 次世代ドラフター / FoRE シナジー & 推論時精度スケーリング

#### 先行研究カタログ（一次 URL 検証済み）
1. **EAGLE-3** (*Li et al., March 2025*, [arXiv:2503.01840](https://arxiv.org/abs/2503.01840)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - 従来の特徴回帰損失を廃止し、**低・中・高層のマルチレイヤ隠れ状態融合（Multi-Layer Feature Fusion）＋ Training-Time Test（学習時マルチステップ自己展開）**で直接トークン予測。最大 **6.5× 高速化**（EAGLE-2 比 ~1.4×）。
2. **DFlash** (*UCSD, Feb 2026*, [arXiv:2602.06036](https://arxiv.org/abs/2602.06036)) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - ブロック拡散並列ドラフター（~0.8B）で 1 回の順伝播で全ブロック生成（EAGLE-3 比最大 2.5×）。`DFly2`（[arXiv:2611.34776](https://arxiv.org/abs/2611.34776)）はこの系統にターゲット疎 KV / Index 共有を導入。
3. **SpecOPD** (*Nov 2026*, [arXiv:2611.02846](https://arxiv.org/abs/2611.02846)) — `[L3: モデル大改修]`
   - **Branch-Parallel On-Policy Distillation**＋E2E-TV 損失。ハイブリッド構成（Tree Mask + Sparse Indexer Group + **GDN Indexed State Replay**）に完全対応し、受理長 **`+41.45%`**・学習スループット **16.09×**・生成 **3.56×**。
4. **FoRE (*Fork and Regenerate*)** (*ICLR 2027 査読版*) — `[L3: モデル大改修]`＋`[L2: エンジン大改修]`
   - ネイティブ MTP で 1 語目を早期分岐し、可変長可視プレフィックス対応 DFlash で後続を再生成（Qwen3.5 で `τ` 1.53–1.55×）。`IKISUGI-phase0` で実装済み。
5. **HASS** (*ICLR 2025*, [arXiv:2408.15766](https://arxiv.org/abs/2408.15766)) / **Clover-2** ([arXiv:2408.00264](https://arxiv.org/abs/2408.00264)) / **Speculative Decoding Meets Quantization** ([arXiv:2505.22179](https://arxiv.org/abs/2505.22179)) — `[L3]`/`[L2]`
   - 4-bit 量子化ターゲットでは過大なツリー検証が計算律速を起こすため、コンパクトな検証幅（`T <= 6..8`）とドラフター 4-bit 量子化が不可欠。
6. **推論時精度スケーリング（訓練不要）**:
   - **DoLa** (*ICLR 2024*, [arXiv:2309.03883](https://arxiv.org/abs/2309.03883)) / **SLED** (*NeurIPS 2024*, [arXiv:2411.02433](https://arxiv.org/abs/2411.02433)) — `[L0]`＋`[L2]`: 中間層ロジット対比による事実性向上（TruthfulQA +12–17 pt）。
   - **CAD (*Context-Aware Decoding*)** (*Shi et al., 2023*, [arXiv:2305.14739](https://arxiv.org/abs/2305.14739)) — `[L0]`: $\log P(y|x,c) - \alpha \log P(y|x)$ で長文コンテキスト忠実度を強化。
   - **Self-Consistency** (*ICLR 2023*, [arXiv:2203.11171](https://arxiv.org/abs/2203.11171)) / **STAND** (*June 2025*, [arXiv:2506.04708](https://arxiv.org/abs/2506.04708)) — `[L0]`＋`[L2]`: 複数 CoT 多数決＋ゼロ VRAM の確率的適応 N-gram ドラフトで Best-of-N 遅延を **60–65% 削減**。
   - **RSD (*Reward-Guided Speculative Decoding*)** (*ICML 2025*, [arXiv:2501.19324](https://arxiv.org/abs/2501.19324)) — `[L2]`: PRM によるステップ単位受理で最大 4.4× FLOP 削減＋MATH500 平均 +3.5 pt。

#### 敵対的監査 Verdict（FoRE の 64K–1M 崖を解消し、ゼロ KV でドラフター＆推論精度を押し上げる）
1. **EAGLE-3 3 層特徴融合 × DFly2 (`[L3: モデル大改修]`＋`[L2: エンジン大改修]`)**:
   - 現行 DFly2 の `inj_proj` は最終層隠れ状態と埋め込み `[N, 2N]`（52.4M）のみを受け取る。ここへ EAGLE-3 流に **低・中・高 3 層（例 `[L15, L35, L63]`）の隠れ状態を連結した `[N, 4N]`（104.9M）** へ拡張しても、追加コストは **`+52.43M` params = `+28.1 MiB` (`Q4_K`)・`0 B` KV**、Verify 時のコピーも `2 × 20 KiB` (`< 2 µs`) のみ。GDN＋QSA の中層意味表現をドラフターへ直結し、現行 `DFly2`（`tau=1.83–2.39`）と `MTP`（`tau=2.47–3.26`）のギャップを縮める。
   - これに `qsa-dfly2 Phase 6`（5 層 Track B `[47, 51, 55, 59, 63]`, `+0.390 GiB Q4_K`, `wakeup_dead_gates`, `SpecOPD`, `48K v2`, `make_qkx2 + imatrix Q4_K/IQ4_XS`）および `PR #11 v2.2` の **FoRE 可変長可視プレフィックス学習（Ground-Truth `L <= 4`）** を統合する。
2. **重大発見 — 64K〜1M 実充填における `blk.64` 密 MTP の遅延・VRAM 崖と解決策 (`[L0]`/`[L2]`/`[L3]`)**:
   - [`IKISUGI-phase0` 実測](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/README.md#L65-L73) で、**`blk.64` MTP は QSA Indexer を持たない密 Full Attention** であるため、64K 実充填時点で `mtp1 = 3.78–3.90 ms` に跳ね上がり、`FoRE 1b` が `41.93 tok/s` へ失速（`DFly2 p5` 単体 `50.73 tok/s` に敗北）した。**1M 実充填では `2.125 GiB` の密スキャンが `~6–60 ms/step` 規模となり完全破綻する**。
   - **3 段階の解消策**:
     - 即時 `[L0]`/`[L2]`: **`pos >= 48K` で自動的に MTP をオフにし `DFly2` 単体へ切替えるハイブリッド制御**。
     - 本命 `[L2]`（学習ゼロまたは微調整）: **`blk.64` MTP の KV キャッシュを局所ウィンドウ `W = 4,096` に制限** → VRAM **`2.125 GiB → 8.5 MiB`（`-2.12 GiB` 解放！）** かつ 1M 実充填でも `mtp1 < 0.8 ms` の定数時間に固定（`FoRE 1b` が 1M 実充填でも `55–60+ tok/s` を維持可能、要 64K での `τ` 維持率確認）。
     - 究極 `[L2]`＋`[L3]`: **`blk.64` MTP に Layer 63 の QSA `top_blocks`（Index Share）を流用する「Sparse MTP」**（さらに L63 MLA KV 共有まで踏み込めば追加 KV ゼロ＋1M 長距離予測力維持）。
3. **推論時精度スケーリング（1M 単機 V100 での現実解と却下案）**:
   - **`DoLa` / `SLED` — 不採用（Reject）**: Qwen3.8 の `lm_head`（`248K × 5120`）は 1 回射影するだけで **`~1.7 ms`**（`FoRE head=1.71 ms` 実測）。4〜8 層をプローブすると `+6.8–13.6 ms/tok`（**-20%〜-35% 減速**）になり、投機 Verify（`T=6`）では 6 倍に膨らんで投機デコードを破壊する。さらに 48 層の GDN（長距離疎検索を持たない）と最終 QSA 層を対比すると、事実性向上ではなく「疎検索情報の過大増幅・歪み」を招く。
   - **未学習 `LoopCD-Hidden` — 不採用（Reject）**: ループ学習していない凍結 GDN+QSA 重みをそのままループさせると $S_t$ 状態と層ノルム不整合で即崩壊する（`LoopRes` / `Looped-Qwen3.8` `[L3]` の Stage 3 学習が必須前提）。
   - **Shared-Prefix `Best-of-N` / Self-Consistency (`N=4..8`) ＋ `STAND` ＋ `CAD` — 採用推奨（`[L0]`＋`[L2]`）**:
     - 1M プレフィックスを 1 回 Prefill 後、不変の 1M KV を共有して `N=4` 枝（各枝 `1K–2K` 推論サフィックス）を展開すると、1 枝あたりの追加メモリは **GDN 状態 `72 MiB` + 2K MLA KV `15.7 MiB` ≈ `~93 MiB`**、**`N=4` でも合計わずか `~373 MiB`** であり、`3.8–5.0 GiB` の空き VRAM に余裕で収まる。
     - `CAD`（Context-Aware Decoding）は「コンテキストなし（クエリのみ）」パスの KV が $O(1)$（数 KB）で済むため、1M 長文 QA のハルシネーション抑止に VRAM 増ほぼゼロで効く（要 2 パス分の計算コスト対比）。

---

## 4. 全手法マスタ比較表（DR-6 総合評価）

| 手法 / 改修案 | 分類タグ | 1M KV / VRAM 変化 | 学習・開発コスト | 精度 / 速度への期待効果 | 判定 |
|---|---|---|---|---|---|
| **Prefix-Cached 128K–512K Indexer + MLA 結合 Tail-FT** (DSA Stage 1+2 / SeerAttention-R) | `[L3: モデル大改修]` | **`0.000 GiB`** | `10–25 GPUh` (`1×H100/B200`) | 128K `-5.0 pt` 欠損解消＋1M (`0.195%`) 選択崩壊防止（**最大 ROI**） | **最優先採用** |
| **層別非均一 `kQsaTopBlocks`** (`L3..15: 256` / `L27,35,43,47,51: 768–1024`) | `[L1: キャリブレーションのみ]`＋`[L2: エンジン大改修]` | **`0.000 GiB`**（`+0–144 MiB` scratch） | 1 日 C++＋校正 | デコード遅延ほぼ不変で長距離リコール層捕捉率底上げ | **最優先採用** |
| **4 層ピンポイント `r=512`** (`L27,31,43,47 → 512`) ＋ **Output-Aware SVD** | `[L1: キャリブレーションのみ]`＋`[L3: モデル大改修]` | **`+0.352 GiB`** (`8.227 GiB`) | 2×V100 `~5–8 GPUh`（C++ 改修ゼロ） | 均一 `r=512` の 31% VRAM で最大残差層と V 側 65–75% 誤差を直撃 | **最優先採用** |
| **`Opal` On-Policy 自己蒸留** (`R3` チェックポイント、GDN+MLA 軌跡適合) | `[L3: モデル大改修]` | **`0.000 GiB`** | 2×V100 `12–20 GPUh` (`1×B200 ~1.5h`) | 48 層 GDN $S_t$ の長期自己生成ドリフト解消、実戦コード・長文思考改善 | **最優先採用** |
| **Windowed `blk.64` MTP (`W=4096`) / 自動 `pos<48K` 切替 / L63 Index-Share Sparse MTP** | `[L0: 完全追加学習なし]`→`[L2: エンジン大改修]` | **`-2.12 GiB`**（`2.125G → 8.5M`） | 1–3 日 C++ | 64K–1M 実充填の密 MTP 遅延崖（`3.9→60 ms`）を解消し +2.12 GiB 解放 | **最優先採用** |
| **EAGLE-3 3 層融合 (`[L15,35,63]→inj_proj`) + DFly2 Phase 6 (5L `Q4_K` + `SpecOPD` + FoRE 可視学習)** | `[L3: モデル大改修]`＋`[L2: エンジン大改修]` | `+0.418 GiB` wt (`0 B` KV) | `15–30 GPUh` (`1×H100/B200`)＋3 日 C++ | ターゲット劣化ゼロで `DFly2` `τ` を `MTP` 水準〜AngelSpec 級へ引き上げ | **強く推奨** |
| **GDN 状態 `FP16+SR`（PR #9）または `FP32` + `inv_rms F16`** | `[L2: エンジン大改修]` | **`-0.055 GiB` 純減** (`+72M - 128M`) | 1 日 C++（学習ゼロ） | `>128K` 減衰凍結・丸め消失を完全根絶しつつ純 VRAM 削減 | **強く推奨** |
| **Hybrid Full-GQA `Q4_0` on `L35 + L63`**（`r=512` SMEM 壁突破） | `[L2: エンジン大改修]`＋`[L3: モデル大改修]` | **`+1.125 GiB`** (`9.000 GiB`, 均一 r512 同等) | 3–5 日 C++ (`ly.is_mla`)＋2×V100 `~4h` | 均一 `r=512` では不可能な `L35` (`+0.00226` KL)・`L63` (`+0.74 pt` Top-1) を直接解放 | **条件付き推奨**（`r=512` 後に不足時） |
| **Shared-Prefix `Best-of-N` (`N=4`) + `STAND` + `CAD`** | `[L0: 完全追加学習なし]`＋`[L2: エンジン大改修]` | **`+0.373 GiB`** (`N=4`, 2K suffix) | 2–4 日 C++（学習ゼロ） | 1M Prefill 共有のまま難問推論・長文 QA 忠実度をテスト時スケール | **推奨**（用途別） |
| **Core Looped 化 (`L24..39` × $T=2..3$: `LoopRes` + `TALA` + `LoopCD-Hidden`)** | `[L3: モデル大改修]`＋`[L2: エンジン大改修]` | `~+0.1–0.3 GiB`（2 バンク疎 MLA） | 大規模（Stage 3 専用プロジェクト） | 27B 重みのまま実質 80–96 層相当の推論力・思考長 50%+ 削減 | **次期 Stage 3**（B5/Tail-FT 確定後） |
| **`xKV` 層間 Aligned SVD ＋ `ArkVale`/`ESS` CPU オフロード** | `[L1: キャリブレーションのみ]`＋`[L2: エンジン大改修]` | KV 1/3〜オフロード | 中〜大（C++ ページング） | 単機 1M では不要だが、**2M–4M 拡張・マルチバッチ時**の切り札 | **2M+ 拡張用保留** |
| **8 ペア CLA (`r=512 + Q8 c_kv + FP16/Q8 k_rope`) / `KVPath-Residual`** | `[L1]` / `[L3]` | `+0.50 GiB` (FP16 rope) / `-1.38 GiB` (Q8) | 大（再蒸留＋DFly2 破損） | 4 層 GDN 間隔で表現崩壊（Step-0 MSE 13×）、`Q4→Q8` 利得 `<0.0012 nat` と不釣合 | **却下（罠）** |
| **層別 `c_kv Q8_0` 化 / `FlagRot` on `c_kv`** | `[L1]` / `[L2]` | `+0.813 GiB` (4L Q8) / `0 B` (FlagRot) | 小〜中 | 封印 `test100` 全 16 層 Q4→Q8 差が `0.00096 nat` のため理論上限極小 | **却下（低 ROI）** |
| **GDN ↔ QSA 層タイプ変換**（QSA 増設 / 置換） | `[L3: モデル大改修]` | `+0.555 GiB/層` | 極めて大 | 3:1 (25%) は既に最適域。再学習難度・VRAM コストともに割に合わない | **却下** |
| **`DoLa` / `SLED` / 未学習 `LoopCD-Hidden`** | `[L0: 完全追加学習なし]`＋`[L2: エンジン大改修]` | `0 B` | 1–2 日 C++ | `lm_head` 1.7 ms/層で -20〜35% 減速・投機 Verify 破壊・GDN 対比歪み | **却下** |

---

## 5. 推奨実行ロードマップ（フェーズ別 Go/No-Go ゲート）

### Phase I（即効・ゼロ/極小学習、1〜3 日・V100 単機で完結）
1. **`[L0]`/`[L2]` Windowed `blk.64` MTP（`W=4096`）＋ `pos < 48K` 自動切替**（`-2.12 GiB` 解放、64K–1M 実充填での `FoRE 1b` 遅延崖を検証）。
2. **`[L2]` GDN 状態 `FP16+SR`（PR #9）vs `FP32`（`+72 MiB`）＋ `inv_rms F16`（`-128 MiB`）** の 32K/128K 長文 `<think>` 完走率・反復ループ率比較。
3. **`[L1]`＋`[L2]` 層別非均一 `kQsaTopBlocks`（`L3..15=256`, `L27/35/43/47/51=768` 等）** の 128K `qsa-bench-240` 実測（`-12/240` ギャップの無学習改善幅を定量化）。

### Phase II（MLA B5 精度極限化、2×V100 ~1–2 日 or 1×B200 数時間）
1. **`[L1]`＋`[L3]` `R1`（Output-Aware / Hessian 重み付き Cholesky RRR ＋ 4 層ピンポイント `r=512`: `L27, 31, 43, 47`, `+0.352 GiB`）**: カーネル変更ゼロで `mla_v4/dev` KL・`recall` Top-1 回復を確認。
2. **`[L3]` `R2`（`o_proj LoRA × 16` + WSD）→ `R3`（`Opal` On-Policy 自己蒸留）**: 生徒自己生成軌跡で 48 層 GDN $S_t$ ドリフトを抑制。
3. **条件分岐ゲート**: `R3` 完了後でも `L35` / `L63` の Top-1・コード劣化が目標未達なら、均一 `r=512` ではなく **Hybrid Full-GQA `Q4_0`（`L35 + L63`, `9.000 GiB`）** へ進む。

### Phase III（1M RULER 根治 & 次世代ドラフター完成、1×H100/B200 `25–55 GPUh`）
1. **`[L3]` Prefix-Cached 128K–512K Indexer + MLA 結合 Tail-FT（DSA Stage 1+2）**: 128K `qsa-bench-240` で Dense 対比 `-5.0 pt → <= -1.0 pt` 以内、かつ 1M NIAH（YaRN 4×）高リコールを実証。
2. **`[L3]`＋`[L2]` EAGLE-3 3 層特徴融合（`[L15, L35, L63] → inj_proj`）＋ DFly2 Phase 6（5 層 `Q4_K` + `SpecOPD` + FoRE 可視プレフィックス学習）**: 1M 実充填でも `50–60+ tok/s`・100% bit-exact 達成。
3. **`[L0]`＋`[L2]` Shared-Prefix `Best-of-N` (`N=4`) + `STAND` + `CAD`** を高難度推論・長文根拠厳密 QA モードとして `--serve` に統合。

---

## 6. 検証済み一次ソース・リポジトリ参照一覧

### 6.1 リポジトリ一次ファイル（READ-ONLY 確認済み）
- `qsa-mla`:
  - [DESIGN.md](file:///home/ryu/projects/qsa-mla/docs/DESIGN.md), [FINDINGS.md](file:///home/ryu/projects/qsa-mla/docs/FINDINGS.md), [SOURCES.md](file:///home/ryu/projects/qsa-mla/docs/SOURCES.md), [ENGINE_DESIGN.md](file:///home/ryu/projects/qsa-mla/docs/ENGINE_DESIGN.md)
  - [b4_rank_alloc.json](file:///home/ryu/projects/qsa-mla/configs/b4_rank_alloc.json), [mla_layer.py](file:///home/ryu/projects/qsa-mla/src/qsa_mla/mla_layer.py), [svd_init.py](file:///home/ryu/projects/qsa-mla/src/qsa_mla/svd_init.py)
  - [train_phase1_local.py](file:///home/ryu/projects/qsa-mla/scripts/train_phase1_local.py), [train_phase2_b4.py](file:///home/ryu/projects/qsa-mla/scripts/train_phase2_b4.py)
  - [smoke_1m_b4.txt](file:///home/ryu/projects/qsa-mla/results/phase_b4/smoke_1m_b4.txt), [swapback_b4_dev50.json](file:///home/ryu/projects/qsa-mla/results/phase_b4/swapback_b4_dev50.json), [sealed_test_b4_vs_baselines.json](file:///home/ryu/projects/qsa-mla/results/phase_b4/sealed_test_b4_vs_baselines.json)
  - 設計ブランチ: `docs/deep-research-20261202` (`DEEP_RESEARCH_ACTION_PLAN_20261202.md`), `design/mla-accuracy-v5-options` (`PROPOSAL_MLA_ACCURACY_V5.md`), `design/dfly2-phase5-specopd-q4` (`PROPOSAL_DFLY2_PHASE5.md`), `design/gdn-fp16-sr-state` (`PROPOSAL_GDN_FP16_SR.md`), `design/fore-mtp-dfly2-fusion` (`PROPOSAL_FORE_MTP_DFLY2.md`)
- `IKISUGI-phase0`:
  - [qsa27b_engine.cu](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu), [qsa27b_kernels.cuh](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh), [dfly2_drafter.cuh](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/dfly2_drafter.cuh)
  - [2026-12-02-v100-fore-mtp-dfly2/README.md](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/README.md)
- `qsa-indexer-forge` / `qsa-dfly2`:
  - [qsa-indexer-forge/README.md](file:///home/ryu/projects/qsa-indexer-forge/README.md), [qsa-indexer-forge/docs/evaluation.md](file:///home/ryu/projects/qsa-indexer-forge/docs/evaluation.md)
  - [qsa-dfly2/docs/PHASE6_ARCH_ENGINE_PLAN.md](file:///home/ryu/projects/qsa-dfly2/docs/PHASE6_ARCH_ENGINE_PLAN.md), [qsa-dfly2/docs/PHASE6_TRAINING_PLAN.md](file:///home/ryu/projects/qsa-dfly2/docs/PHASE6_TRAINING_PLAN.md)

### 6.2 検証済み論文・技術報告 URL 一覧（全件実検索／一次台帳確認済み）
- **層間 KV / 潜在共有**: CLA ([arXiv:2405.12981](https://arxiv.org/abs/2405.12981)), YOCO ([arXiv:2405.05254](https://arxiv.org/abs/2405.05254)), CLSA ([arXiv:2606.06467](https://arxiv.org/abs/2606.06467)), MiniCache ([arXiv:2405.14366](https://arxiv.org/abs/2405.14366)), KVSharer ([arXiv:2410.18517](https://arxiv.org/abs/2410.18517)), MLKV ([arXiv:2406.09297](https://arxiv.org/abs/2406.09297)), LCKV ([arXiv:2405.10637](https://arxiv.org/abs/2405.10637)), xKV ([arXiv:2503.18893](https://arxiv.org/abs/2503.18893)), KVPath ([arXiv:2611.16072](https://arxiv.org/html/2611.16072v1)), KV-Kaizen ([alphaXiv:2609.37988](https://www.alphaxiv.org/abs/2609.37988))
- **MLA 変換・低ランク・回転量子化**: DeepSeek-V2 ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434)), MHA2MLA ([arXiv:2502.14837](https://arxiv.org/abs/2502.14837)), TransMLA ([arXiv:2502.07864](https://arxiv.org/abs/2502.07864)), MLAfication ([arXiv:2610.17202](https://arxiv.org/abs/2610.17202)), Palu ([arXiv:2407.21118](https://arxiv.org/abs/2407.21118)), LoRC ([arXiv:2410.03111](https://arxiv.org/abs/2410.03111)), ASVD ([arXiv:2312.05821](https://arxiv.org/abs/2312.05821)), SVD-LLM ([arXiv:2403.07378](https://arxiv.org/abs/2403.07378)), SVD-LLM V2 ([arXiv:2503.12340](https://arxiv.org/abs/2503.12340)), GQLA/TransGQLA ([arXiv:2605.15250](https://arxiv.org/abs/2605.15250)), YouZhi ([arXiv:2606.05868](https://arxiv.org/abs/2606.05868)), AdaRoPE ([arXiv:2607.19363](https://arxiv.org/abs/2607.19363)), FlagRot ([arXiv:2611.03992](https://arxiv.org/abs/2611.03992)), RoLaQ ([arXiv:2610.20686](https://arxiv.org/abs/2610.20686)), OptR ([arXiv:2608.02691](https://arxiv.org/abs/2608.02691)), AscMLA ([arXiv:2611.26106](https://arxiv.org/html/2611.26106v1)), Opal ([arXiv:2609.31947](https://arxiv.org/html/2609.31947v1))
- **ハイブリッド線形注意 & Indexer / 疎検索**: GDN ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)), FG²-GDN ([arXiv:2604.19021](https://arxiv.org/abs/2604.19021)), DAMP ([arXiv:2608.27513](https://arxiv.org/abs/2608.27513)), Scale-State Feedback ([arXiv:2610.15139](https://arxiv.org/abs/2610.15139)), MiniMax-01 ([arXiv:2501.08313](https://arxiv.org/abs/2501.08313)), MiniMax-M1 ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)), Jet-Nemotron ([arXiv:2508.15884](https://arxiv.org/abs/2508.15884)), Hymba ([arXiv:2411.13676](https://arxiv.org/abs/2411.13676)), LoLCATs ([arXiv:2410.10254](https://arxiv.org/abs/2410.10254)), MambaInLlama ([arXiv:2408.15237](https://arxiv.org/abs/2408.15237)), MOHAWK ([arXiv:2408.10189](https://arxiv.org/abs/2408.10189)), DeepSeek-V3.2 DSA ([arXiv:2512.02556](https://arxiv.org/abs/2512.02556)), ESS ([arXiv:2512.10576](https://arxiv.org/abs/2512.10576)), NSA ([arXiv:2502.11089](https://arxiv.org/abs/2502.11089)), SeerAttention ([arXiv:2410.13276](https://arxiv.org/abs/2410.13276)), SeerAttention-R ([arXiv:2506.08889](https://arxiv.org/abs/2506.08889)), Quest ([arXiv:2406.10774](https://arxiv.org/abs/2406.10774)), ArkVale ([arXiv:2409.10668](https://arxiv.org/abs/2409.10668)), TidalDecode ([arXiv:2410.05076](https://arxiv.org/abs/2410.05076)), InfLLM ([arXiv:2402.04617](https://arxiv.org/abs/2402.04617)), DuoAttention ([arXiv:2410.10819](https://arxiv.org/abs/2410.10819))
- **次世代ドラフター & 推論時スケーリング**: EAGLE-3 ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840)), DFlash ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)), DFly2 ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776)), SpecOPD ([arXiv:2611.02846](https://arxiv.org/abs/2611.02846)), HASS ([arXiv:2408.15766](https://arxiv.org/abs/2408.15766)), Clover-2 ([arXiv:2408.00264](https://arxiv.org/abs/2408.00264)), Speculative Decoding Meets Quantization ([arXiv:2505.22179](https://arxiv.org/abs/2505.22179)), DoLa ([arXiv:2309.03883](https://arxiv.org/abs/2309.03883)), SLED ([arXiv:2411.02433](https://arxiv.org/abs/2411.02433)), CAD ([arXiv:2305.14739](https://arxiv.org/abs/2305.14739)), Self-Consistency ([arXiv:2203.11171](https://arxiv.org/abs/2203.11171)), STAND ([arXiv:2506.04708](https://arxiv.org/abs/2506.04708)), RSD ([arXiv:2501.19324](https://arxiv.org/abs/2501.19324)), LoopRes ([arXiv:2611.31094](https://arxiv.org/abs/2611.31094)), TALA ([arXiv:2611.39694](https://arxiv.org/abs/2611.39694))

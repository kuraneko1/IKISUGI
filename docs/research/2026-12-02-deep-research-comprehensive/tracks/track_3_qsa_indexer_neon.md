# DeepResearch Track 3 (DR-3): Sparse Attention（QSA v2 Indexer）＆ 1M Retrieval / RULER 精度回復 総合調査レポート（Volta V100 32GB `sm_70`）

- **作成日**: 2026-12-02
- **対象システム**: `Qwen3.8-27B QSA v2` + Phase B4 層別可変ランク MLA（`alloc_5_6_5_keep59`：`R ∈ {256×5, 384×6, 512×5}`、平均 `R=384`、`c_kv` `Q4_0` + `k_rope` `dr=4` `Q8_0` + Exact KNorm `FP32` = `504 B/tok/層`、1M KV = `7.88 GiB`）
- **ターゲット HW**: 単機 Tesla V100 / PG500-216 32GB（`sm_70`, 80 SM, HBM2 ピーク `900 GB/s` / 実効 `~750 GB/s`, FP16 HMMA.884 `125 TFLOPS`, FP32 `15.7 TFLOPS`, FP8/BF16 Tensor Core なし, PCIe Gen3 x16 実効 `~11 GB/s`, Host DDR4 実効 `~50 GB/s`）
- **現行 1M ベースライン**: 1M Plain `38.83 tok/s`（`25.75 ms/tok`）、空き VRAM **`3.63 GiB`**（1M + DFly2-Q8: `43.40 tok/s`、空き `~2.2 GiB`）
- **監査対象ソース（READ-ONLY）**:
  - `/home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh`
  - `/home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu`
  - `/home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/dfly2_drafter.cuh`
  - `/home/ryu/projects/IKISUGI-phase0/engine/include/strata/kernels/rope_scaling.hpp`
  - `/home/ryu/projects/qsa-mla/docs/`（`DESIGN.md`, `ENGINE_DESIGN.md`, `FINDINGS.md`, `SOURCES.md`, `docs/deep-research-20261202:docs/DEEP_RESEARCH_ACTION_PLAN_20261202.md`）

---

## 0. エグゼクティブ・サマリー（コード実測で判明した 4 大根本原因と最優先施策）

`IKISUGI-phase0` の実カーネルを全行監査し、2024–2026 年の最新疎アテンション文献（計 30 本超・全 URL 検証済み）と V100 `sm_70` の帯域・VRAM 制約を突合した結果、**1M 検索 / RULER 精度劣化の 4 大構造原因**と**即時着手すべき回復ロードマップ**が確定した。

> **重要訂正（実測仕様）**: 依頼前提では `kQsaIdxDim=64` とされていたが、`qsa27b_kernels.cuh:15-18` の実実装は **`kQsaIdxDim = 128`**（先頭 `n_rot = 64` 次元が RoPE、後半 `64..127` が NoPE）、`kQsaIdxHeads = 4`（MQA 型：Q 4 ヘッド / 共有 K 1 ヘッド）、`kQsaBlock = 4`、`kQsaTopBlocks = 512`（最大 `2,048` tok/層 + 未完了末尾 `1..4` tok）である。以下の全数式・VRAM・帯域算出は実測値 `kQsaIdxDim = 128` に基づく。

### 実コード監査で発覚した 4 大ボトルネック

1. **【最重大バグ級・`[L0]`】`src/qsa27b/` に YaRN / `rope_scaling` が一切未接続**
   - リポジトリ内の `engine/include/strata/kernels/rope_scaling.hpp`（`orig_ctx=262144`, `freq_base=1e7`, `beta_fast=32`, `beta_slow=1`）に完全な YaRN 実装が存在するにもかかわらず、`src/qsa27b/` では `k_qsa_v2_k_pool` (`L952, 981`)、`k_qsa_v2_q_prep` (`L1006`)、`k_mla_q_prep` (`L2876`)、`k_mla_kv_write` (`L3055`) の全箇所で未スケール `theta = pos * powf(1e7f, -2*p/64)` がハードコードされている。
   - 256K 超過（`pos = 500K..1M`）では、本来単調な長距離帯域であるペア `p = 22, 23, 24`（波長 `408K / 675K / 1.12M` tok）が $180^\circ$ を跨いで**位相反転（$\cos\Delta\theta < 0$）**を起こし、MLA 本体と Indexer の双方で 1M 検索が構造的に崩壊する。
2. **【最重大欠陥・`[L0]`】`k_qsa_v2_select_topk` に Attention Sink・直近ローカル窓のピン留めが一切ない（＋`0.0f` タイブレーク偏り）**
   - `k_qsa_v2_select_topk` (`L1206-1429`) および全疎 MLA カーネル（`L3345-3348`, `L3559-3560`, `L3832-3833`）で強制可視となるのは未完了末尾ブロック `tail_start = (pos / 4) * 4 .. pos` の **`1..4` トークンのみ**（`pos % 4 == 0` の瞬間は直前トークン `pos-1` すら保証されない）。
   - Sink ブロック `0..3`（トークン `0..15`）も直近ブロック `[n_completed - W .. n_completed - 1]` も完全に Top-512 競争へ晒されており、1M コンテキスト中の微小な正 ReLU ノイズが 512 ブロック以上立つと **Sink と直近窓が同時追放**される。逆に `score > 0` が 512 ブロック未満の場合は `L1337` の昇順走査により `0.0f` タイが `idx = 0, 1, 2, ...` から埋まり、直近ブロックが系統的に脱落する。
3. **【構造的希釈・`[L0/L1/L2]`】`k_qsa_v2_k_pool` の 4-token 平均プーリング（6 dB 希釈）＋ `ReLU` 不可逆ハードゼロ化**
   - 4 トークン中 1 トークンだけが Needle の場合、`m_b = (u + v_1 + v_2 + v_3)/4` → `RMSNorm(m_b)` により信号振幅は **`0.5×`（`-6.02 dB`、信号エネルギー 25% vs ノイズ 75%）** へ半減し、さらにヘッド別 `ReLU(<q_h, k_b>)` が負〜境界値を **厳密 `0.0f`** へ切り捨てるため、1M 背景（`262,144` ブロック）に埋没して永久に回収不能となる。
   - **厳密数理による棄却証明**: 訓練済み `idx_q_proj` / `idx_k_proj` へ追加学習なしで **Quest のチャネル別 `[min, max]` バウンディングボックスを適用する案は数理的に破綻する**（`d=128` での正の包絡線バイアスが **`+105.13/head`（4 ヘッド計 `+420.5`）** 発生して高分散ノイズブロックが Needle を圧殺＋`p=0` でブロック内 RoPE が **`171.89°` 位相反転**＋`RMSNorm` 非線形不整合）。
   - **厳密 HW による棄却証明**: **ヘッド別（24H）または KV グループ別（4G）の個別 Top-K（DuoAttention / Ada-KV / HeadKV 型）は V100 `sm_70` の共有 KV MLA と根本的に非互換**（HBM2 読込が **`2.29×〜13.71×`** 爆発し、`k_qsa_mla_decode_splitk_wmma` の 24 ヘッド共有 `c_kv` + HMMA.884 効率が崩壊）。
4. **【2026 最新研究との画期的合流・`[L1]`】「Blind Layer（盲目層）」局在 × Phase B4 極小 MLA の GPU 内完全救済**
   - 最新論文 *Lost in a Few Heads* ([arXiv:2611.21917](https://arxiv.org/abs/2611.21917), Nov 2026) が証明した通り、ブロック疎検索の RULER 崩壊（例：97% → 29.8%–54.1%）は大半がごく少数の「盲目ヘッド/層」に集中する。
   - **Phase B4 MLA ならではの奇跡的 HW 条件**: 我々の 1M KV は 1 層あたり僅か **`504 MiB`**（`R=256` 層は `432 MiB`）で既に V100 32GB 内に全常駐している。そのため、キャリブレーションで特定した **上位 1〜2 層の盲目 MLA 層だけを GPU 内で Exact Dense MLA 実行** しても、追加 VRAM は **`0 B`**（逆に `idx_pooled` 64–128 MiB 削減）、HBM2 理論増分は **`0.705 ms/層`**（実効 `~1.1–1.5 ms/層`、2 層でも 1M Decode `38.83 → ~35–36 tok/s` の **-5〜10% のみ**）で、PCIe オフロード（`48 ms/層`）や CPU 計算（`10.6 ms/層`）を完全に回避しながら RULER 精度を劇的に回復できる。

---

## 1. 現行 QSA v2 Indexer コード精密監査（`IKISUGI-phase0`）

### 1.1 実アーキテクチャ定数・テンソル配置・VRAM 内訳（`ctx = 1,048,576`）

| 項目 | 実測値 / 式 | 根拠箇所 | 1M 時サイズ（16 QSA 層計） |
|---|---|---|---:|
| QSA 対象層 | `l ∈ {3, 7, 11, ..., 63}`（4 層ごと、間に 3 GDN + 3 FFN） | `qsa27b_engine.cu:519` | 16 / 64 層 |
| `kQsaBlock` | `4` tok/block（`max_blks = 262,144` @ 1M） | `qsa27b_kernels.cuh:15`, `engine.cu:801` | — |
| `kQsaIdxDim` | **`128`**（先頭 `n_rot=64` RoPE + 後半 `64` NoPE） | `qsa27b_kernels.cuh:16`, `engine.cu:288` | — |
| `kQsaIdxHeads` | `4`（`idx_q_proj: [512, 5120]`, `idx_k_proj: [128, 5120]`） | `qsa27b_kernels.cuh:17`, `engine.cu:88-89` | — |
| `kQsaTopBlocks` | `512`（`512×4 = 2,048` tok + 末尾 `1..4` tok） | `qsa27b_kernels.cuh:18` | — |
| `idx_k_pre[qi]` | リングバッファ `[4096, 128]` FP16（**4,096 tok 超で上書き消滅**） | `qsa27b_kernels.cuh:913`, `engine.cu:875` | `16.0 MiB`（`1 MiB/層`） |
| `idx_pooled[qi]` | `[262144, 128]` FP16（唯一の 1M 永続 Indexer キャッシュ） | `qsa27b_engine.cu:876` | **`1,024.0 MiB` (`1.00 GiB`)** |
| `idx_scores` | `[T, 262144]` FP32（Prefill スクラッチ、`T` は `ctx>=512K` で `512` に制限） | `qsa27b_engine.cu:982, 3532-3535` | **`512.0 MiB`**（`T=512`）/ `2.0 GiB`（`T=2048`） |
| `top_blocks` / `snap` / `ver` | `[T, 512]` + DFly2 用 3 層（`L51, L55, L59`, `qi=12..14`） | `qsa27b_engine.cu:907-908, 983, 1459-1474` | `1.05 MiB` |
| Phase B4 MLA KV | `c_kv` Q4_0 (`216 B` @ R=384) + `k_rope` Q8_0 (`272 B`) + `inv_rms` F32 (`16 B`) | `qsa27b_engine.cu:863-874` | **`7.88 GiB`**（平均 `504 B/tok/層`） |

### 1.2 現行 Indexer 演算パイプラインの厳密数式

1. **Key 蓄積 (`k_qsa_v2_k_append`, `qsa27b_kernels.cuh:915-927`)**:
   $$k_{\text{pre}}[\text{pos}] = \mathrm{FP16}\!\left(\mathrm{RMSNorm}(k_{\text{raw}}[\text{pos}]) \odot w_{\text{pre}}\right) \in \mathbb{R}^{128}$$
2. **4-Token 平均プーリング＋再 RMSNorm＋ブロック先頭 RoPE (`k_qsa_v2_k_pool` / `_dyn`, `L929-987`)**:
   $$m_b = \frac{1}{4}\sum_{j=0}^{3} k_{\text{pre}}[4b+j], \qquad \tilde{k}_b = \mathrm{RMSNorm}(m_b) \odot w_{\text{k\_norm}}, \qquad \hat{k}_b = \mathrm{RoPE}_{64}(\tilde{k}_b,\; \text{pos}=4b)$$
3. **Query 準備 (`k_qsa_v2_q_prep`, `L989-1012`) & スコアリング (`k_qsa_v2_score*`, `L1014-1196`)**:
   $$q_{t,h} = \mathrm{RoPE}_{64}\!\left(\mathrm{RMSNorm}(q_{\text{raw}}[t,h]) \odot w_{\text{q\_norm}},\; \text{pos}=t\right), \qquad S(t,b) = \sum_{h=0}^{3}\mathrm{ReLU}\!\left(\langle q_{t,h}, \hat{k}_b \rangle\right)$$
   - DeepSeek-V3.2 の Lightning Indexer（[arXiv:2512.02556](https://arxiv.org/abs/2512.02556)）と比べ、**① `B=1` でなく `B=4` 平均プーリング**、**② 学習済みヘッド重み $w_{t,h}$ がない（一律 `1.0` 加算）** の 2 点が最大の差分。
4. **Top-512 選択 (`k_qsa_v2_select_topk`, `L1206-1429` / `_tree`, `L1583-1805`)**:
   - 3 パス（11-11-10 bit）Radix Histogram で `[0 .. n_completed - 1]` から純粋に上位 512 ブロックを選択（`max_completed <= 512` 時は `k_qsa_v2_trivial_topk`, `L2829-2840`）。
   - **重要**: 下流カーネル（`k_qsa_mla_sparse_flash_wmma`, `L3557-3586`; `k_qsa_mla_decode_splitk_wmma`, `L3827-3836`）は `blks[0..n_sel-1]` の重複排除を行わないため、ピン留め実装時は**重複ゼロ（互いに素な範囲分割）**が絶対不変条件となる。

---

## 2. テーマ別ディープリサーチ（数理証明 × 最新論文 × V100 `sm_70` 定量評価）

### 2.1 Mean-Pool Needle 希釈の解消（`[L0]` / `[L1]` / `[L2]` / `[L3]`）

#### (A) 希釈と ReLU ハードゼロ化の厳密数理
ブロック $b$ 内の 1 トークン $k_{\text{pre}}[4b] = u$ が Needle、残り 3 トークン $v_1, v_2, v_3$ が無相関ノイズ（各 $\mathrm{RMS}\approx 1$, $\|u\|_2 \approx \|v_j\|_2 \approx \sqrt{128} \approx 11.31$）とすると：
- 平均 $m_b = \frac{1}{4}(u + v_1 + v_2 + v_3)$ の RMS は $\frac{1}{2}$ となるため、`RMSNorm(m_b)` 後は：
  $$\tilde{k}_b \approx \frac{1}{2}u + \frac{1}{2}(v_1 + v_2 + v_3)$$
- **信号対雑音比（SNR）**: Needle 成分ノルムは $0.5\sqrt{d}$、ノイズ合成ノルムは $\frac{\sqrt{3}}{2}\sqrt{d} \approx 0.866\sqrt{d}$。コサイン類似度は **`0.5×`（`-6.02 dB`）** に半減し、エネルギー比は `1:3` へ低下する。
- **ReLU 不可逆ゼロ化**: Needle コサイン $\rho_h$ に対し $\langle q_{t,h}, \hat{k}_b\rangle \sim \mathcal{N}(0.5\,\rho_h d,\; 0.75\,d)$（$\sigma_{\text{noise}} = \frac{\sqrt{3}}{2}\sqrt{128} \approx 9.80$）。$\rho_h = 0.15$ でも **`16.4%`**、$\rho_h = 0.10$ で **`25.7%`** の確率で $\le 0$ となり `ReLU` がヘッド寄与を厳密 `0.0f` に潰す。周辺 3 トークンが定型文/区切り記号で負の相関を持つ場合、決定的に `0.0f` へ消滅し、1M 中の約 26 万個のゼロスコア背景ブロックと同列化して永久に喪失する。

#### (B) 追加学習なし（`[L0]`）で Quest `[min, max]` は QSA v2 に適用できるか？ → **厳密に不可（棄却）**
Quest ([arXiv:2406.10774](https://arxiv.org/abs/2406.10774)) および ArkVale ([NeurIPS 2024](https://openreview.net/forum?id=vH4Q7K9c0R)) のチャネル別 min-max バウンディングボックスを、凍結された `idx_q_proj` / `idx_k_proj` へそのまま差し込むと、**3 重の数理破綻**が発生する：

1. **高次元包絡線バイアス（`+105.13/head`, 4 ヘッド計 `+420.5`）**:
   $k_{\min,i} = \mu_i - \frac{\Delta k_i}{2}$, $k_{\max,i} = \mu_i + \frac{\Delta k_i}{2}$ と置くと、Quest スコアは：
   $$\sum_{i=0}^{127}\max(q_i k_{\min,i},\, q_i k_{\max,i}) = \sum_{i=0}^{127} q_i \mu_i + \sum_{i=0}^{127} |q_i|\frac{\Delta k_i}{2}$$
   標準正規近似（単位 RMS, $d=128$）では $\mathbb{E}[|q_i|] = \sqrt{2/\pi} \approx 0.7979$、4 標本半幅 $\mathbb{E}[\Delta k_i / 2] = \mathbb{E}[\max_4 \mathcal{N}(0,1)] \approx 1.0294$ より：
   $$\mathbb{E}[\text{Bias}_{\text{head}}] = 128 \times 0.7979 \times 1.0294 \approx \mathbf{+105.13} \quad (4\text{ヘッド合計 } \mathbf{+420.5})$$
   真の Needle 信号（$\rho d \approx 25.6\text{–}64.0$）を圧倒する正のバイアスが**分散の大きい無関係ノイズブロック**に付与され、低分散 Needle ブロックを逆転・圧殺する上、全ヘッドが正値化して `ReLU` のスパース弁別能も破壊される。
2. **ブロック内 RoPE `171.89°` 位相反転と非可換性**:
   `rope_base = 1e7, n_rot = 64` の最高周波ペア $p=0$ は $\omega_0 = 1.0\text{ rad/tok}$。4 トークン内（$j=0..3$）で $3\omega_0 = \mathbf{3.00\text{ rad} = 171.89^\circ}$（$\cos 3 = -0.9900$）、$p=1$ でも $103.87^\circ$ 回転する。RoPE 適用後に min-max を取ると同一キーでも $[-R, +R]$ へ発散し、RoPE 適用前に取ると `RoPE_64` の 2D 回転と非可換で上界が崩れる（SGDR [arXiv:2609.22884](https://arxiv.org/abs/2609.22884) の理論解析とも一致）。
3. **Post-Pool `RMSNorm` 非線形性**:
   `k_qsa_v2_k_pool` は $\mathrm{RMSNorm}(\frac{1}{4}\sum k_{\text{pre}})$ であり、個別トークンの `RMSNorm` と単一の `inv_rms` を共有しない。

#### (C) 現実的に機能する希釈解消アーキテクチャと 1M VRAM / HBM2 帯域比較（16 QSA 層, `d=128`）

Quest min-max の代わりに、**実トークン内積の最大値（Token-Level Max / Subblock）** または **Coarse-to-Fine 2 段階再評価**（LRSA [arXiv:2611.27233](https://arxiv.org/abs/2611.27233), Twilight [arXiv:2502.02770](https://arxiv.org/abs/2502.02770), Lost in a Few Heads [arXiv:2611.21917](https://arxiv.org/abs/2611.21917)）を採れば、`+105/head` の包絡線バイアスを **完全ゼロ化** できる。特に **`RoPE(4b)` 固定の個別トークンキー** $\hat{k}_{b,j} = \mathrm{RoPE}_{64}(\mathrm{RMSNorm}(k_{\text{pre}}[4b+j])\odot w_{\text{k\_norm}}, 4b)$ を使えば、4 トークン同一時に現行 `idx_pooled` と恒等一致しつつ、ブロック内 `171.89°` RoPE 分布ズレを回避しながら希釈を 6 dB → **0 dB** にできる（`RoPE(4b)` vs `RoPE(4b+j)` は RULER 検証セットで即 A/B 比較可能）。

| Indexer キー構成（`ctx=1M`, 16 層, `d=128`） | ブロック数 / 層 | バイト / 要素 | 合計 VRAM (16L) | Decode HBM2 読込時間 (@750 GB/s 実効) | 希釈度 / ゼロ再学習適性 | 分類 |
|---|---:|---:|---:|---:|---|---|
| **現行 FP16 Mean `B=4`** | 262,144 | 256 B | **1,024.0 MiB** | **1.432 ms** | `-6.02 dB`（ベースライン） | — |
| **Row-INT8 / Q8_0 Mean `B=4`** | 262,144 | 132 / 136 B | **528 / 544 MiB** | **0.738 / 0.761 ms** | `-6.02 dB`（**`-480〜496 MiB` 解放・`-0.67 ms` 高速化**） | `[L0]` |
| **Row-INT8 / Q8_0 Subblock `B=2`（全 16 層）** | 524,288 | 132 / 136 B | **1,056 / 1,088 MiB** | **1.477 / 1.521 ms** | **`-3.01 dB`（希釈半減・現行比 VRAM/速度ほぼ同等！）** | `[L0+L2]` |
| **混合解像度（通常 12 層 `B=4` INT8 + 盲目 4 層 `B=1` INT8）** | 262K / 1M | 132 B | **924.0 MiB** | **1.292 ms** | **盲目 4 層で `0 dB` 希釈、しかも現行より `-100 MiB` 省 VRAM＆高速！** | `[L1+L2]` |
| **全 16 層 `B=1` Row-INT8 / Q8_0** | 1,048,576 | 132 / 136 B | **2,112 / 2,176 MiB** | **2.954 / 3.042 ms** | **`0 dB` 希釈**（`+1.1 GiB` VRAM、`+1.5 ms`） | `[L0+L2]` |
| **全 16 層 `B=1` Q4_0** | 1,048,576 | 72 B | **1,152.0 MiB** | **1.611 ms** | `0 dB` 希釈だが `d=128` 内積の Q4 量子化 SNR 低下リスク | `[L0+L2]` |
| **2 階層 Coarse `B=16` Mean → `B=4`/`B=1`** | 65,536 | 256 B | **256.0 MiB** | **0.358 ms** | **NG（Coarse `B=16` で `-12 dB` 希釈し 1-tok Needle を初段で落とす）** | `[L0+L2]` |
| **Quest FP16 / INT8 min-max `B=4`** | 262,144 | 512 / 272 B | 2,048 / 1,088 MiB | 2.863 / 1.521 ms | **棄却（`+105/head` バイアス + `171.89°` RoPE 破綻）** | `[L0]`不可 |
| **SeerAttention-R (`concat(Max, Min, Avg)`)** | 任意 | 3×投影 | 学習次第 | 学習次第 | 根本解だが Indexer 重み再蒸留が必須 | `[L3]` |

> **最重要インサイト**: `idx_pooled` を FP16 → **Row-INT8 (`132 B`: 128B INT8 + FP32 scale)** へ落とすだけで **`496 MiB` の VRAM と `0.69 ms/tok` の HBM 帯域がタダで浮く**。その余剰を **盲目 4 層の `B=1` INT8 化（計 `924 MiB`：現行比 `-100 MiB` ＆ `-0.14 ms`）** または **全 16 層 `B=2` INT8 化（計 `1,056 MiB`）** に再投資すれば、V100 の空き VRAM `3.63 GiB` を一切圧迫せず平均プーリング希釈を劇的に改善できる。

---

### 2.2 Training-Free Retrieval Guardrails：Sink / Local Window、層別 vs ヘッド別予算、動的閾値

#### (A) Attention Sink & 直近ローカル窓の強制ピン留め（`[L0]`・最優先即効薬）
- **根拠論文**: StreamingLLM ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453), ICLR 2024)、NSA ([arXiv:2502.11089](https://arxiv.org/abs/2502.11089), ACL 2025 Best Paper — 圧縮・選択・スライディング窓の 3 枝必須性を実証)。
- **現行コード欠陥**: `k_qsa_v2_select_topk` (`L1206-1429`) と `k_qsa_v2_select_topk_tree` (`L1583-1805`) はグローバル Top-512 のみ。`0.0f` タイ時は `idx = 0, 1, ...` から埋まり直近窓が飢餓、`score > 0` が 512 ブロック超なら Sink `0..3` と直近窓の双方が追放される。
- **厳密な `[L0]` パッチ設計（重複ゼロ保証・VRAM 増 `0 B`・レイテンシ増 `~0.00 ms`）**:
  - `N_sink = 4` ブロック（先頭 16 トークン）＋ `N_recent = 32` ブロック（直近 128 トークン）＝ `N_pin = 36` ブロックを無条件確定し、残り **`K_global = 512 - 36 = 476` ブロック** を互いに素な内部区間 **`[N_sink, n_completed - N_recent)`** のみから Radix Select する。
  - 具体的には `sc_eff = sc + N_sink`, `n_eff = n_completed - N_sink - N_recent` として既存ヒストグラム・出力ループを回し、書出し時に `idx + N_sink` をオフセット加算すれば重複確率は **厳密 0%**（下流の重複非排除カーネルを壊さない）。
  - `k_qsa_v2_select_topk_tree` にも各ノード `n_completed = (pos0 + td->depth[t]) / 4` で同一ロジックを適用。`d_pos` デバイス読込のままのため **CUDA Graph 100% 維持**、DFly2 (`snap_top_blocks[0..2]`) にも自動的に Sink + 直近窓が伝播する。
  - *(代替: 加算型 `512 + 36 = 548` ブロックは疎 MLA 読込 `+7.0%`（`+0.07 MiB/層`）かつ `top_blocks` / `snap_top_blocks` / `ver_top_blocks` のストライド拡張が必要だが、`K_global=512` を全く削らない利点がある。)*

#### (B) 層別予算配分 vs ヘッド別予算配分（DuoAttention / Ada-KV / HeadKV / PyramidKV / LAVa / Lost in a Few Heads）
- **ヘッド別（24H）/ KV グループ別（4G）Top-K の V100 `sm_70` 定量棄却**:
  `k_qsa_mla_decode_splitk_wmma` (`L3970-4010`) および `k_qsa_mla_sparse_flash_wmma` (`L3606-3645`) では `R=384` の 1 トークンあたり `504 B`（`c_kv` `216 B` + `4×k_rope` `272 B` + `4×inv_rms` `16 B`）を **24 Q ヘッド全体で 1 回だけ** HBM2 から読み出す（`2,048 tok × 504 B = 0.984 MiB/層`、`16 層計 15.75 MiB`）。
  - **4 KV グループ別 Top-K**: 各グループが個別 `288 B/tok`（`216+68+4`）を読んでも `4 × 2048 × 288 B = 2.250 MiB/層`（**`2.29×` 帯域増**、`c_kv` は **`4×`**）、HMMA `M`-tile 効率半減（`6/16`）、Indexer 計算も `4×`。
  - **24 Q ヘッド別 Top-K**: 最良レイアウトでも `24 × 2048 × 288 B = 13.50 MiB/層`（**`13.71×` 帯域増**、16 層 `216 MiB/tok`）、共有行レイアウトなら **`24.0×`**、さらに HMMA.884 Tensor Core が使えず SIMT 落ちする。しかも QSA v2 は `idx_heads = 4` のみで 24 ヘッド独立スコア自体を持たない。
  - したがって **DuoAttention** ([arXiv:2410.10819](https://arxiv.org/abs/2410.10819))・**Ada-KV** ([arXiv:2407.11550](https://arxiv.org/abs/2407.11550))・**HeadKV** ([arXiv:2410.19258](https://arxiv.org/abs/2410.19258)) の「ヘッド単位で異なるスパース集合を持つ」流儀は、MLA + `sm_70` においては **不適（棄却）**。
- **層別非均一 Top-K (`K_l`, `[L1]`) ＋ 盲目層 GPU Dense MLA フォールバック（`[L1]`・大本命）**:
  - **PyramidKV** ([arXiv:2406.20653](https://arxiv.org/abs/2406.20653))・**LAVa** ([arXiv:2509.09754](https://arxiv.org/abs/2509.09754), EMNLP 2025 Findings)・**Lost in a Few Heads** ([arXiv:2611.21917](https://arxiv.org/abs/2611.21917), Nov 2026) の知見を **16 層 MLA 単位** へ適用する。
  - 既存の `k_qsa_v2_select_topk` (`L1207`) と全 MLA 疎カーネル (`L3485, L3812`) は既に `top_k` を実行時引数として受け取り、`k_qsa_mla_decode_splitk_wmma` (`L3847`) は `n_sel_arr[t]` から `total_tiles = (n_kv + 31) >> 5` を動的算出している。
  - したがって、16 層の平均予算 $\bar{K} = 512$（合計 `8,192` ブロック）を厳密維持しつつ、検索感度の低いストリーミング寄り MLA 層を `K_l = 128..256` に絞り、RULER 盲目/検索 MLA 層へ **`K_l = 1024..1536`（4,096〜6,144 トークン）** を配分しても、**24H 共有 KV 効率 100% 維持・平均 HBM 帯域増 `0.00%`・CUDA Graph 完全互換**（`top_blocks` バッファ増は `K_max=1536, T=512` でも僅か **`+2.0 MiB`**）。
  - さらに **最上位 1〜2 層の「盲目層」を GPU 上で Exact Dense MLA 実行** する場合の V100 `sm_70` コスト：
    - 1 層 1M KV 容量 = **`504 MiB`**（`R=256` 層 `L27` 等なら `432 MiB`、`R=512` 層なら `576 MiB`）。
    - HBM2 読込下限: `528.5 MB / 750 GB/s = 0.705 ms/層`（Q4_0/Q8_0 デクォント＋HMMA 込み実効 `~1.1–1.5 ms/層`、FLOPs = `41.9 GFLOPs/層` vs V100 125 TFLOPS）。
    - 追加 VRAM: **`0 B`**（むしろその層の `idx_pooled` 64 MiB を削減可能）。2 層 Dense 化でも Decode は `25.75 → ~28.0–28.8 ms/tok`（**`34.7–35.7 tok/s`**、速度低下 `-8%` 以内で *Lost in a Few Heads* の RULER 劇的回復を狙える）。

#### (C) 動的閾値（FlexPrefill / XAttention / SampleAttention / Twilight / ETA）と層間再利用（TidalDecode / IndexCache / MLI）
- **動的閾値・`top_p` 選択（`[L0/L1]`）**:
  - FlexPrefill ([arXiv:2502.20766](https://arxiv.org/abs/2502.20766), ICLR 2025 Oral)・XAttention ([arXiv:2503.16428](https://arxiv.org/abs/2503.16428), ICML 2025)・SampleAttention ([arXiv:2406.15486](https://arxiv.org/abs/2406.15486), MLSys 2025)・Twilight ([arXiv:2502.02770](https://arxiv.org/abs/2502.02770), NeurIPS 2025 Spotlight)・ETA ([arXiv:2609.20888](https://arxiv.org/abs/2609.20888), Sep 2026) は、固定 $K$ の代わりに累積質量閾値（top-$p$）や動的スコア閾値で、RULER の集約系タスク（CWE/FWE 等、注意分布がロングテールになるタスク）の精度崩壊を防ぐ。
  - **QSA v2 特有の罠（生の L1 `top_p` 禁止）**: QSA v2 のスコア $S(t,b) = \sum_h \mathrm{ReLU}(\cdot) \ge 0$ は未正規化 ReLU 和であるため、26 万ブロックに微小ノイズ $\epsilon \approx 0.05$ が乗るだけで総和が $\sim 13,000 \gg S_{\text{needle}}$ となり、生の累積和 `top_p` は毎トークン `K_max` に張り付く。
  - **実用設計（`[L0/L1]`）**: `k_qsa_v2_select_topk` 内で **相対最大値閾値** $S(t,b) \ge \max(\tau_{K_{\max}},\, \gamma \cdot S_{\max})$ を $[K_{\min}, K_{\max}]$（例：`[256, 1536]`）にクランプするか、上位 `K_max` 候補内の Softmax 温度付き `top_p`（Twilight 型）を適用する。下流カーネルおよび DFly2 (`dfly2_drafter.cuh:872`) は既に動的 `n_sel` を読むため **CUDA Graph 安全**。
- **層間インデックス再利用（TidalDecode [arXiv:2410.05076](https://arxiv.org/abs/2410.05076), IndexCache [arXiv:2603.12201](https://arxiv.org/abs/2603.12201), ADIndex [arXiv:2611.12956](https://arxiv.org/abs/2611.12956), MLI [arXiv:2611.03768](https://arxiv.org/abs/2611.03768)）**:
  - **ハイブリッド構成固有の重大警告**: Qwen3.8-27B の 16 QSA 層は `L3, L7, L11, ..., L63` と **間に 3 層の GDN + 3 層の SwiGLU FFN（計 6 サブ層）** を挟んでいる（`qsa27b_engine.cu:519`）。DeepSeek-V3.2 のような連続フル注意層と異なり、4 層隔たった MLA 層間の Top-K Jaccard 一致率は大幅に低下するリスクが高い。しかも 1M Decode 時の Indexer 走査コストは 1 層あたり僅か `~0.09 ms`（16 層計 `1.43 ms`、全体の `5.5%`）しかないため、**無検証の層間再利用は「`0.09 ms` 節約のために Needle を落とす」悪手**。導入前には必ず 16 層ペア間の RULER Top-512 Jaccard 計測（`[L1]`）を必須ゲートとすべき。

---

### 2.3 Prefill vs Decode 整合、1M Prefill VRAM 壁（`StreamIndex`）、および YaRN / RoPE 破綻

1. **YaRN / `rope_scaling.hpp` 接続（`[L0]`・1M RULER 回復の絶対前提）**:
   - 現行 `src/qsa27b/` は `rope_scaling.hpp` を一切呼ばず未スケール `rope_base = 1e7, n_rot = 64` を固定使用（`qsa27b_engine.cu:288, 298`）。
   - 波長 $\lambda_p = 2\pi \cdot (10^7)^{2p/64}$ より：
     - $p=22$ ($\lambda_{22}=408\text{K}$): 256K で `0.64 cyc` → 1M で **`2.57 cyc`**
     - $p=23$ ($\lambda_{23}=675\text{K}$): 256K で `0.39 cyc (140°)` → 1M で **`1.55 cyc (559°)`**
     - $p=24$ ($\lambda_{24}=1.12\text{M}$): 256K で `0.23 cyc (84°)` → 1M で **`0.94 cyc (338°)`**
   - 既存の `rope_scaling.hpp`（`orig_ctx=262144`, `factor=4`, `beta_fast=32`, `beta_slow=1` → 補正帯域 `p=14..22`, `mscale=1.1386`）を `k_mla_q_prep`, `k_mla_kv_write`, `k_qsa_v2_q_prep`, `k_qsa_v2_k_pool*` および各 `_tree` 版へ接続するだけで、VRAM 増 `0 B`・速度差 `~0.00 ms` で 256K→1M の位相崩壊を修復できる。
   - **RiRoPE ([arXiv:2611.37952](https://arxiv.org/abs/2611.37952), Nov 2026) からの警告**: 疎選択トークンの連番再インデックスは **推論時のみ適用すると 256K RULER が `-21.24 pt` 崩壊する**（ネイティブ再学習 `[L3]` 専用）。絶対に `[L0]` で位置再割当をしてはならない。
2. **Prefill vs Decode 数値パリティ**:
   - `k_qsa_v2_score_wmma` (`L1084-1121`) は `q_idx` を FP32 → FP16 へ丸めて HMMA.884 積和するのに対し、`k_qsa_v2_score_decode` (`L1186-1192`) は FP32 保持で `fmaf` する。相対差は $\sim 10^{-3}$ で概ね一致するが、`0.0f` 境界・512 位境界の微小差を完全ゼロにしたい場合は decode 側でも `q_idx` を FP16 丸め整合するか、逆に Prefill 側で `mscale` 整合を取る。
3. **`idx_scores` 1M Prefill VRAM 壁と `StreamIndex`（[arXiv:2605.02568](https://arxiv.org/abs/2605.02568), `[L0+L2]`）**:
   - `qsa27b_engine.cu:982` は `idx_scores` に `T * max_blks * 4 B` を一括確保している（`T=512`: **`512 MiB`**、`T=1024`: **`1.00 GiB`**、`T=2048`: **`2.00 GiB`**）。これが `L3532-3535` で `ctx >= 512K` 時に `max_chunk = 512` へ強制制限している主因の一つ。
   - `StreamIndex` 流にブロック軸を `B_chunk = 8,192..16,384`（32K–64K トークン）単位でチャンク分割し、`k_qsa_v2_score_wmma` の 16× `idx_pooled` 再利用を保ったまま Running Top-K マージすれば、`idx_scores` は `16–32 MiB` へ激減し、**`480–496 MiB`（`T=512`）〜 `1.94 GiB`（`T=2048`）の VRAM を回収** して 1M Prefill チャンク拡大と空き VRAM 確保を同時達成できる。

---

### 2.4 CPU オフロード厳密再評価 / ShadowKV / MagicPIG の V100 PCIe Gen3 x16 定量検証

基準: PCIe Gen3 x16 実効 **`11 GB/s`**、Host DDR4 実効 **`50 GB/s`**、1M Plain Decode 予算 **`25.75 ms/tok`**（`38.83 tok/s`）。

| オフロード案（1M `ctx=1,048,576`, 16 層） | データ量 / 層（計 16 層） | 1 トークンあたり実効レイテンシ | V100 32GB 判定 | 分類 |
|---|---|---:|---|---|
| **CPU で `idx_pooled` FP16 全 1M 走査** | `64 MiB` (`1.00 GiB`) | DDR4: **`21.47 ms`** + 同期 | **不可**（速度 ~2× 悪化） | `[L2]` |
| **CPU で `k_pre` INT8 全 1M 走査** | `128 MiB` (`2.00 GiB`) | DDR4: **`42.95 ms`** + 同期 | **不可**（速度 ~2.7× 悪化） | `[L2]` |
| **Pinned Host `k_pre` INT8 (`2.0 GiB`) から Top-`M=2048` ブロック（`8,192` tok）を CPU Gather → PCIe H2D 転送して GPU 再評価** | Host `2.0 GiB` / 転送 `1.0 MiB/層`（計 `16 MiB`） | DDR4 gather `0.34 ms` + PCIe bulk `1.53 ms` + 同期 = **`~2.2–3.5 ms`** | **次善策**（GPU に `2 GiB` 入らない場合のみ有効。但し混合 `B=1` INT8 4 層なら GPU 内で `0 ms` PCIe・`-100 MiB` VRAM で完結！） | `[L2]` |
| **盲目 `2..4` 層の Exact MLA KV（`504 MiB/層`）を CPU 計算フォールバック** | `504 MiB/層`（4 層 `1.97 GiB`） | DDR4: **`10.57 ms/層`**（2 層 `21.1 ms` / 4 層 `42.3 ms`） | **オフライン精度優先モード限定**（速度 1/2〜1/2.6）。**PCIe 転送（`48.0 ms/層`）は完全不可** | `[L2]` |
| **【比較・最強解】盲目 `1..2` 層の Exact Dense MLA を GPU HBM2 内で実行** | `504 MiB/層`（既に GPU 常駐！） | HBM2 下限 **`0.705 ms/層`**（実効 `~1.1–1.5 ms/層`） | **圧倒的最良**（追加 VRAM `0 B`、PCIe ゼロ、2 層でも `35–36 tok/s` 維持） | `[L1+L2]` |
| **MagicPIG LSH CPU 計算** ([arXiv:2410.16179](https://arxiv.org/abs/2410.16179)) | LSH ハッシュ + `c_kv` | CPU 上での MLA $W_{UK}, W_{UV}$ 展開が極重 | **MLA 非適合**（`c_kv` が GPU 内に既に収まるため利点が薄い） | `[L0+L2]` |
| **ShadowKV** ([arXiv:2410.21465](https://arxiv.org/abs/2410.21465)) / **RetroInfer** ([arXiv:2505.02922](https://arxiv.org/abs/2505.02922)) | `c_kv` Host オフロード + GPU 索引 | 1M 単一ストリームでは不要；**2M+ / マルチバッチ** 拡張時に有効 | 1M 単機は全 GPU 常駐が優位、2M+ 拡張時の本命設計 | `[L0+L2]` |

---

### 2.5 投影重み不変の極軽量キャリブレーション修正（`[L1]`）

`idx_q_proj` / `idx_k_proj` を一切再学習せず、RULER / Multi-Key NIAH 検証セット（数十〜数百サンプル）上で勾配降下または CMA-ES/座標降下により **合計 128〜160 個の FP32 スカラー（`< 1 KiB`）** だけを最適化する：

1. **ヘッド別重み $w_{l,h}$ ＋ ReLU 救済バイアス $\beta_{l,h}$（16 層 × 4 ヘッド × 2 = 128 float = `512 B`）**:
   $$S(t,b) = \sum_{h=0}^{3} w_{l,h}\,\mathrm{ReLU}\!\left(\langle q_{t,h}, \hat{k}_b \rangle - \beta_{l,h}\right)$$
   - DeepSeek-V3.2 のヘッド重み $w_{t,h}$ の静的近似を復元し、検索特化ヘッドを増幅しつつ、境界 Needle の ReLU ハードゼロ化を $\beta_{l,h} < 0$（または小さな LeakyReLU / Softplus 勾配）で救済、ノイズヘッドは $\beta_{l,h} > 0$ で抑制する。VRAM 増 `0 B`、速度増 `0.00 ms`（`__constant__` メモリ格納）。
2. **NoPE vs RoPE バランス係数 $\alpha_{\text{nope}, l}$（16 層 = `64 B`）**:
   - `k_qsa_v2_q_prep` で後半 64 次元（NoPE 領域 `64..127`）に $\alpha_{\text{nope}, l}$ を乗算し、超長距離（256K–1M）での位置不変セマンティック照合と近距離位置照合の比率を層別に最適化する。

---

## 3. 全手法マスタ分類表（`[L0]` / `[L1]` / `[L2]` / `[L3]`・検証済み URL 付き）

| 分類 | 手法 / 施策名 | 代表論文・検証済み URL | メカニズム概要 | 1M VRAM 増減 | 1M Decode 遅延増減 | V100 `sm_70` × QSA-MLA 判定 |
|---|---|---|---|---:|---:|---|
| **`[L0: 完全追加学習なし]`** | **YaRN (`rope_scaling.hpp`) の `qsa27b` 全カーネル接続** | 既存 `rope_scaling.hpp` + SGDR ([2609.22884](https://arxiv.org/abs/2609.22884)) | `orig_ctx=262144, factor=4` で MLA・Indexer の `p=22..24` 位相反転を解消 | **0 B** | **~0.00 ms** | **P0 必須（最優先）** |
| **`[L0: 完全追加学習なし]`** | **Sink (`N_sink=4`) + 直近窓 (`N_recent=32`) ピン留め** | StreamingLLM ([2309.17453](https://arxiv.org/abs/2309.17453)), NSA ([2502.11089](https://arxiv.org/abs/2502.11089)) | `k_qsa_v2_select_topk` / `_tree` で互いに素な内部範囲から `476` ブロック選出（重複ゼロ、`0.0f` 偏り解消） | **0 B** | **~0.00 ms** | **P0 必須（最優先）** |
| **`[L0: 完全追加学習なし]`** | **`idx_pooled` Row-INT8 / Q8_0 化 (`B=4`)** | 量子化 Indexer（独自・`sm_70` 最適化） | `256 B` → `132/136 B` で VRAM と HBM 読込を半減 | **-480〜-496 MiB** | **-0.67〜-0.69 ms** | **P0 推奨（高精度化の VRAM 原資）** |
| **`[L0: 完全追加学習なし]`** | **動的相対最大閾値 / Softmax Top-$p$ (`select_topk`)** | FlexPrefill ([2502.20766](https://arxiv.org/abs/2502.20766)), Twilight ([2502.02770](https://arxiv.org/abs/2502.02770)), SampleAttention ([2406.15486](https://arxiv.org/abs/2406.15486)), ETA ([2609.20888](https://arxiv.org/abs/2609.20888)) | $S \ge \max(\tau_{K_{\max}}, \gamma S_{\max})$ を $[K_{\min}, K_{\max}]$ クランプ（生の ReLU L1 `top_p` は禁止） | **+2.0 MiB** (`K_max=1536`) | **-0.2〜+0.2 ms** | **P1 推奨（RULER 集約系 CWE/FWE 対策）** |
| **`[L0: 完全追加学習なし]`** | **Quest / ArkVale チャネル別 `[min, max]` (`B=4`)** | Quest ([2406.10774](https://arxiv.org/abs/2406.10774)), ArkVale ([OpenReview](https://openreview.net/forum?id=vH4Q7K9c0R)) | `d=128` 包絡線バイアス `+105/head` + RoPE `171.89°` 反転 + RMSNorm 不整合 | (+1.0 GiB FP16) | (+1.43 ms) | **棄却（数理破綻）** |
| **`[L0: 完全追加学習なし]`** | **推論時のみの連番位置再インデックス（RiRoPE 誤用）** | RiRoPE ([2611.37952](https://arxiv.org/abs/2611.37952)) | 推論時のみの再割当は 256K RULER `-21.24 pt` 崩壊と実証済み | 0 B | 0 ms | **禁止（`[L3]` 専用）** |
| **`[L1: キャリブレーションのみ]`** | **盲目層プロファイル＋層別非均一 `K_l` ($\bar{K}=512$)** | Lost in a Few Heads ([2611.21917](https://arxiv.org/abs/2611.21917)), LAVa ([2509.09754](https://arxiv.org/abs/2509.09754)), PyramidKV ([2406.20653](https://arxiv.org/abs/2406.20653)) | 16 層を RULER プローブし、盲目層へ `K_l=1024..1536`、冗長層へ `128..256` 配分 | **+2.0 MiB** | **~0.00 ms** | **P0/P1 最高 ROI（24H 共有 MLA 完全維持）** |
| **`[L1: キャリブレーションのみ]`** | **盲目 1〜2 層の GPU Exact Dense MLA フォールバック** | Lost in a Few Heads ([2611.21917](https://arxiv.org/abs/2611.21917)), HySparse ([2602.03560](https://arxiv.org/abs/2602.03560)) | 既に GPU 常駐の `504 MiB/層` MLA KV を盲目 1〜2 層だけ全走査（Index 回避） | **0 B**（`-64〜128 MiB`） | **+1.1〜+3.0 ms**（1〜2 層） | **P1 最強の RULER 回復切り札** |
| **`[L1: キャリブレーションのみ]`** | **Indexer スカラー校正（$w_{l,h}, \beta_{l,h}, \alpha_{\text{nope}, l}$）** | DeepSeek-V3.2 ([2512.02556](https://arxiv.org/abs/2512.02556)), ETA ([2609.20888](https://arxiv.org/abs/2609.20888)) | 16 層計 `144` FP32 スカラーでヘッド重み・ReLU 閾値・NoPE 比重を校正 | **< 1 KiB** | **0.00 ms** | **P1 低コスト高効率** |
| **`[L1: キャリブレーションのみ]`** | **層間インデックス再利用（IndexCache / TidalDecode / MLI）** | TidalDecode ([2410.05076](https://arxiv.org/abs/2410.05076)), IndexCache ([2603.12201](https://arxiv.org/abs/2603.12201)), MLI ([2611.03768](https://arxiv.org/abs/2611.03768)), ADIndex ([2611.12956](https://arxiv.org/abs/2611.12956)) | 隣接 MLA 層で Top-K 再利用（但し間に 3 GDN+FFN 層が介在） | 0 B | -0.09 ms/層 | **要警戒（Jaccard 事前計測必須、効果小）** |
| **`[L1 + L2]`** | **ヘッド別予算配分（DuoAttention / Ada-KV / HeadKV）** | DuoAttention ([2410.10819](https://arxiv.org/abs/2410.10819)), Ada-KV ([2407.11550](https://arxiv.org/abs/2407.11550)), HeadKV ([2410.19258](https://arxiv.org/abs/2410.19258)) | Q ヘッド / KV グループ別に異なる疎ブロック集合を保持 | 増加 | **+0.3〜+2.0 ms**（`2.29×–13.71×` 帯域増） | **棄却（共有 KV MLA と非互換）** |
| **`[L1 + L2]`** | **混合解像度 Indexer（通常 12 層 `B=4` INT8 + 盲目 4 層 `B=1` INT8）** | LRSA ([2611.27233](https://arxiv.org/abs/2611.27233)), Lost in a Few Heads ([2611.21917](https://arxiv.org/abs/2611.21917)) | 盲目 4 層のみ `B=1` (`RoPE(4b)` 固定) Row-INT8 格納で希釈 `0 dB` 化（または全 16 層 `B=2` INT8） | **-100 MiB**（混合） / **+32 MiB**（全 `B=2`） | **-0.14 ms**（混合） / **+0.05 ms**（全 `B=2`） | **P1〜P2 最有力（希釈の根本治療）** |
| **`[L0 + L2: エンジン大改修]`** | **`StreamIndex` チャンク分割 Streaming Top-K** | StreamIndex ([2605.02568](https://arxiv.org/abs/2605.02568)) | `B_chunk=8K..16K` タイル化で `idx_scores` を `512 MiB..2 GiB` → `16–32 MiB` へ圧縮 | **-480 MiB〜-1.94 GiB** | **0 ms** (Prefill 専用) | **P1 必須（1M Prefill メモリ解放）** |
| **`[L0 + L2: エンジン大改修]`** | **Coarse Top-$M=2048$ → 厳密トークン再評価（GPU / Pinned Host）** | LRSA ([2611.27233](https://arxiv.org/abs/2611.27233)), Twilight ([2502.02770](https://arxiv.org/abs/2502.02770)), DoubleSparse ([2408.07092](https://arxiv.org/abs/2408.07092)) | 1 段目 `B=4` Top-`2048` → 2 段目 `k_pre` INT8（GPU `+2 GiB` or Host PCIe）or 実 MLA QK 再順位 | `+2.0 GiB` (GPU) / `0 B` GPU (Host) | `+0.05 ms` (GPU) / `+2.2–3.5 ms` (PCIe) | **P2 有力（全層 `B=1` 化が必要な場合）** |
| **`[L0 + L2: エンジン大改修]`** | **Prefill 構造疎（MInference / XAttention / SpargeAttn）** | MInference ([2407.02490](https://arxiv.org/abs/2407.02490)), XAttention ([2503.16428](https://arxiv.org/abs/2503.16428)), SpargeAttn ([2502.18137](https://arxiv.org/abs/2502.18137)) | Prefill 専用の反対角/縦斜め疎・量子化アテンション（FP8/Hopper 依存大） | 低 | Prefill 専用 | **P3（V100 では QSA WMMA + StreamIndex が優先）** |
| **`[L0 + L2: エンジン大改修]`** | **KV オフロード＆ベクトル検索（ShadowKV / RetroInfer / PQCache / ClusterKV / InfiniGen / MagicPIG / Loki）** | ShadowKV ([2410.21465](https://arxiv.org/abs/2410.21465)), RetroInfer ([2505.02922](https://arxiv.org/abs/2505.02922)), PQCache ([2407.12820](https://arxiv.org/abs/2407.12820)), ClusterKV ([2412.03213](https://arxiv.org/abs/2412.03213)), InfiniGen ([2406.19707](https://arxiv.org/abs/2406.19707)), MagicPIG ([2410.16179](https://arxiv.org/abs/2410.16179)), Loki ([2406.02542](https://arxiv.org/abs/2406.02542)) | CPU RAM への KV 退避 + GPU 側低ランク/ANNS/LSH 検索 | 1M は GPU 常駐済のため不要 | PCIe Gen3 x16 が律速 | **2M+ / マルチバッチ拡張時の設計候補** |
| **`[L3: モデル大改修]`** | **QSA v3 Indexer 再蒸留（`B=1`/`B=2`, `concat(Max,Min,Avg)`, $w_{t,h}$, YaRN 1M, LatentIndex / RiRoPE / MoBA）** | SeerAttention-R ([2506.08889](https://arxiv.org/abs/2506.08889)), DeepSeek-V3.2 ([2512.02556](https://arxiv.org/abs/2512.02556)), LatentIndex ([2610.04635](https://arxiv.org/abs/2610.04635)), RiRoPE ([2611.37952](https://arxiv.org/abs/2611.37952)), MoBA ([2502.13189](https://arxiv.org/abs/2502.13189)), HySparse2 ([2609.26368](https://arxiv.org/abs/2609.26368)) | 1M 領域でのネイティブ再蒸留（`concat(Max,Min,Avg)` ゲート、学習済みヘッド重み、YaRN 適合） | 設計次第 | 設計次第 | **長期本命（Stage 3/4 後、L0–L2 限界突破時）** |

---

## 4. V100 32GB (`sm_70`) 実装優先度ロードマップ（推奨実行順）

### Phase A（即時・`[L0]`・実装 1 日以内・VRAM 増 `0 B`・速度劣化 `0%`）
1. **YaRN (`rope_scaling.hpp`) を `src/qsa27b/` の全 MLA & Indexer カーネルへ接続**（`orig_ctx=262144`, `factor=ctx/262144`）。
2. **`k_qsa_v2_select_topk` & `k_qsa_v2_select_topk_tree` に `N_sink=4`（16 tok）+ `N_recent=32`（128 tok）の重複ゼロ・ピン留めを実装**（内部区間から `476` ブロック選択、`0.0f` タイ偏り解消）。
3. **検証ゲート**: 64K / 128K / 256K / 512K / 1M の RULER（NIAH-S/MK2/MK3, VT, CWE, FWE）および `qsa-bench-240` で Dense Oracle vs 現行 QSA v2 vs Phase A を計測し、**16 層それぞれの「盲目度（Oracle 対比リコール損失）」をログ出力**する。

### Phase B（短期・`[L1]`・キャリブレーションのみ・追加 VRAM `<= 2 MiB`）
4. **盲目層プロファイルに基づく 2 段防御**:
   - まず **層別非均一 `K_l`（$\bar{K}=512$, 例: `128..1536`）＋ Indexer スカラー校正（$w_{l,h}, \beta_{l,h}, \alpha_{\text{nope}, l}$）＋ 相対最大閾値動的 `n_sel`** を適用（速度・VRAM コストほぼゼロ）。
   - それでも MK3 / 1M 検索で取りこぼしが残る **最上位 1〜2 層の盲目 MLA 層のみ、GPU 内 Exact Dense MLA モード** を有効化（`+1.1〜3.0 ms/tok`、追加 VRAM `0 B`、PCIe ゼロ）。

### Phase C（中期・`[L0/L1 + L2]`・エンジン改修・VRAM 削減しつつ希釈根治）
5. **`StreamIndex` チャンク分割 Scoring + Top-K マージ** を導入し、1M Prefill の `idx_scores` を `512 MiB..2 GiB` → `16–32 MiB` へ圧縮。
6. **`idx_pooled` の Row-INT8 化**（`1,024 MiB` → `528 MiB`）を実施し、浮いた `496 MiB` を **盲目 4 層の `B=1` Row-INT8（`RoPE(4b)` vs `RoPE(4b+j)` A/B 検証）** または **全 16 層 `B=2` Row-INT8** へ再投資して Mean-Pool 希釈を構造的に解消。

### Phase D（長期・`[L3]`・必要時のみ）
7. Phase A–C で 1M RULER が教師 Dense 比 95%+ に届かない場合のみ、**QSA v3 Indexer 再蒸留**（`B=1` または `B=2` + `concat(Max, Min, Avg)` + 学習済みヘッド重み $w_{t,h}$ + 1M YaRN Tail-FT）へ進む。

# DeepResearch Track 4 (DR-4): Speculative Decoding 先端研究と V100 FoRE / MTP / DFly2 最適化ロードマップ

- **作成日**: 2026-12-02
- **対象システム**: `IKISUGI-phase0`（単機 `Tesla V100-PCIE-32GB`, `sm_70`, HBM2 900 GB/s, CUDA 13.0）
- **対象モデル**: `Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf`（48 層 Gated DeltaNet [GDN] + 16 層 QSA v2 MLA + ネイティブ 1 層 Dense MTP `blk.64` `Q6_K/Q8_0`, 語彙数 `248,320`）
- **ドラフター**: `dfly2-p5`（3 層 GQA クロスアテンション + `IntraBlockCorrection`, ターゲット `L51/L55/L59` の QSA-MLA sparse KV を直接参照する KV キャッシュレス構造, `Q8_0`, `48,128` 語彙ショートリスト `draft_vocab_48k_v2.txt`）
- **参照実測ベースライン**:
  - [README.md](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/README.md)
  - [domain_summary.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/domain_summary.csv)
  - [runs_longctx.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv)
  - ソースコード（READ-ONLY 精査）: [qsa27b_engine.cu](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu), [qsa27b_kernels.cuh](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh), [dfly2_drafter.cuh](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/dfly2_drafter.cuh), [sampler.cu](file:///home/ryu/projects/IKISUGI-phase0/engine/src/kernels/cuda/sampler.cu)
  - 設計書: `PROPOSAL_FORE_MTP_DFLY2.md` (`design/fore-mtp-dfly2-fusion`), `PROPOSAL_DFLY2_PHASE5.md` (`design/dfly2-phase5-specopd-q4`)

### 改修レベル分類凡例
本レポートでは **すべての手法** を以下の 4 段階に明示分類する。
- **`[L0: 完全追加学習なし]`**: 重み変更・オフラインキャリブレーション不要。推論ロジック・サンプリング検証・ルーティング・KV ウィンドウ制御・検索ドラフト等の純推論改修。
- **`[L1: キャリブレーションのみ]`**: 勾配更新なし。V100 実機プロファイル（`verify_ms(T)` テーブル、クロスオーバー `pos*`、Sequoia DP トポロジ、閾値・混合係数）のオフライン校正のみ。
- **`[L2: エンジン大改修]`**: CUDA カーネル再設計、KV レイアウト変更、GDN 木検証アルゴリズム置換（TreeWY）、$O(1)$-SRAM 検証カーネル等の中〜大規模エンジン改修。
- **`[L3: モデル大改修]`**: ドラフターまたはターゲット重みの再学習・蒸留・アーキテクチャ刷新（EAGLE-3, HASS, DFlash, Judge 等）。

---

## エグゼクティブサマリー（5 つの決定的発見）

1. **`64K` 実充填での `FoRE` 失速の真因は「Dense `blk.64` の HBM 帯域効率 5.68%」と「O(pos) 線形スキャン」の二重苦**:
   - `runs_longctx.csv` の 2 点線形回帰より、`mtp1_ms(pos_K) = 0.9873 + 0.04260 * pos_K` ms（傾き `42.60 µs/K-tok`）。`blk.64` の `Q8_0/Q8_0` KV は `2,176 B/tok`（`HKV=4, HD=256`）ゆえ、実効 HBM 帯域は **`51.08 GB/s`（V100 900 GB/s のわずか 5.68%）** に過ぎない。原因は [qsa27b_kernels.cuh:2438-2550](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L2438-L2550) の 34B 非整列 1-byte スカラロードと 4-tok 毎の `__syncthreads()` にある。
   - **即時解**: `[L0/L1]` コンテキスト適応ルーター（Greedy 14 問平均の理論クロスオーバー **`pos* = 64.4K`**、Sampled `T=1.0` は **`>1M`** まで `FoRE 1b` 優位）＋ `[L0/L2]` **MagicDec 型 Sink+Sliding Window リングバッファ (`S=64, W=2048`) を `blk.64` に適用**することで、**`mtp1_ms` を `3.78 ms @ 64K` / `45.66 ms @ 1M` → `~1.08 ms` 定数**へ圧縮しつつ、1M 確保時の MTP KV VRAM を **`2.125 GiB → 4.38 MiB`（`-2.121 GiB` 回収）** できる。なお **QSA `snap_top_blocks` の `blk.64` 再利用は VRAM 削減がゼロになり層・時刻・射影も不一致なため構造的に非推奨**と結論づけた。
2. **`32K Sampled (T=1.0)` で `FoRE 2a-mtp` (`53.15`)・`2a` (`48.04`) が `FoRE 1b` (`57.83`) に大敗した原因をコード行単位で完全証明**:
   - `FoRE 1b`（[qsa27b_engine.cu:2620,2989](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2620)）は $c_1 \sim Q_{\text{mtp}}$ に対し `sample_tokens_spec` の最大結合受理率 $\alpha_1 = 1 - \mathrm{TV}(P, Q_{\text{mtp}})$ を得る。
   - 一方 `FoRE 2a-mtp`（[qsa27b_engine.cu:2678,2919,3006-3028](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2678)）は `sampled=true` でも決定的 top-1/top-2 を強制し、**非分岐の 85/96 ラウンドですら** $Q_{\text{mtp}}$ を捨てて $Y_0 \sim P$ との点質量一致率 $P(m_1)$ に退化していた。さらに `FoRE 2a` は分岐時に確率抽出 $X_A \sim Q_{\text{dfly2}}$ を独立 $Y_0 \sim P$ と照合したため衝突率 $\sum P Q$ へ暴落し、**Branch A 的中率が `1/27 = 3.7%`** に崩壊していた。
   - **厳密数理と `[L0]` 解**: 決定的ペア $(x_A \neq x_B)$ の上限は $P(x_A)+P(x_B)$ で固定だが、確率ドラフトに対する **Sequoia / RRSw（非復元再帰棄却サンプリング）** へ置き換えることで、非分岐時は `1b` と完全同値（$\alpha_1$）、分岐時は $\alpha_1 + (1-\alpha_1)\alpha_2 \ge \alpha_1$ で **`1b` を理論上厳密支配**しつつ `248K` 語彙の厳密無劣化性を保てる。
3. **`FoRE 2a` / `2a-mtp` が Greedy でも `1b` に負ける定量根拠**:
   - 実測回帰より V100 の限界検証コストは **`5.36–5.52 ms/T` (Greedy)**・**`7.20–7.59 ms/T` (Sampled)** であり、[qsa27b_engine.cu:658](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L658) の `kInitVerMs`（`2.0–2.5 ms/T`）が **2 倍超の過小評価**（`T>=5` で `native_quantize_q8_1_il` 融合経路から外れ、`k_gdn_tree_verify` が `96 CTA > 80 SM` で 2-wave 化するため）。
   - この実測コストに基づく分岐損益分岐点は `2a` で **`+0.773 tok/fork`**（実績 `+0.604` で赤字）、`2a-mtp` (`len_b=2`) で **`+0.639 tok/fork`**（実績 `+0.316` で赤字）。`len_b <= 1`（`+0.307 tok/fork` 損益分岐）への制限＋`--fore-fork-p1 0.40–0.45` 厳格化＋`ema_ver_ms` 実機校正（`[L1]`）が必須。
4. **`--fore-mtp-shortlist` (`48K`) は全対比較で純減、不確実性ゲート付きデュアルドラフト確率混合は有望**:
   - `--fore-mtp-shortlist` は `head_ms` を `-1.13 ms` 削るが `mean_tau` を `-5.0%〜-13.3%` 落とし全条件でスループット低下。代わって `m_p1 < 0.50` の低確信度ラウンド限定で `DFly2 s=1` (`~0.45 ms`) と確率混合 $P_{\text{mix}} = w P_{\text{mtp}} + (1-w) P_{\text{dfly}}$（`<0.03 ms`）を行う方が、分岐検証（`+5.5〜11.9 ms`）より圧倒的に低コストな `[L0/L1]` タイブレーカーとなる。
5. **2024–2026 先端研究から V100 27B ハイブリッドへ移植すべき 3 大支柱**:
   - `[L0]` **SAM-Decoding (`arXiv:2411.10666`) / SuffixDecoding (`arXiv:2411.04975`) + Graft (`arXiv:2605.20104`)**: CPU $O(1)$ サフィックスオートマトンで `0 ms` GPU コストの Branch B／長文反復バイパスを接ぎ木（`code_think` / `ja_python` / 長文 CoT で即効）。
   - `[L2]` **TreeWY (`arXiv:2608.20961`) + FlashSpec $O(1)$-SRAM 検証カーネル**: GDN 48 層の広木検証における状態スナップショット／CTA 2-wave 化を三角方程式 1 回へ置換し、将来の `T > 8` 広木検証を解禁。
   - `[L3]` **EAGLE-3 (`arXiv:2503.01840`) + HASS (`arXiv:2408.15766`) + DFlash (`arXiv:2602.06036`)**: 次期 DFly2 学習での多層特徴融合・Training-Time Test・1-pass ブロック拡散化。

---

## 1. 実測ベースラインの定量解剖と V100 ボトルネック構造

### 1.1 実測サマリー（`Tesla V100-PCIE-32GB`, `dfly2-p5` 中心）
[domain_summary.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/domain_summary.csv) および [runs_longctx.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv) から主要指標を再整理する。

| ベンチマーク条件 | `Plain` | `MTP Q8` | `DFly2 p5` | `FoRE 1b (p5)` | `FoRE 2a-mtp (p5)` | `FoRE 2a (p5)` | 勝者 & 構造要因 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **14 問平均 (8K G)** | 40.43 (`1.000`) | — | 50.59 (`1.973`) | **55.75** (`2.217`) | 53.18 (`2.167`) | 51.89 (`2.208`) | `1b` が全 6 ドメイン首位、退避 `-72%` (`1059→298`) |
| **32K Greedy (`p=169`)** | 40.46 (`1.000`) | 67.59 (`3.263`) | 53.96 (`2.247`) | **61.66** (`2.583`) | **61.63** (`2.612`) | 57.04 (`2.557`) | 短 KV では `MTP` 最速、`1b`/`2a-mtp` 僅差 |
| **32K Sampled (`T=1.0`)** | 40.24 (`1.000`) | 64.19 (`3.413`) | 47.83 (`2.179`) | **57.83** (`2.695`) | 53.15 (`2.583`) | 48.04 (`2.521`) | `1b` が `p5` 比 **+20.9%**；`2a`/`2a-mtp` は検証欠陥で失速 |
| **64K 実充填 (`65,536`)** | 37.10 (`1.000`) | **31.10** (`2.083`) | **50.73** (`2.385`) | 41.93 (`2.357`) | 43.77 (`2.538`) | — (`p4`: 40.10) | `mtp1=3.78–3.90 ms` + `head=1.73 ms` で `DFly2` 逆転 |
| **1M 確保 (`p=169`)** | — | — | 49.94 (`2.286`) | **61.22** (`2.783`) | 60.65 (`2.783`) | 55.36 (`2.783`) | 空き VRAM: `DFly2` `5.72 GiB` vs `FoRE` `3.23 GiB` (`-2.49 GiB`) |

### 1.2 V100 (`sm_70`) 固有の 3 つの物理ボトルネック
1. **アーキテクチャの非対称性（重要な事実確認）**:
   - **DFly2 は KV キャッシュを持たない**: [dfly2_drafter.cuh:755-1079](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/dfly2_drafter.cuh#L755-L1079) および [qsa27b_engine.cu:2595-2600](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2595-L2600) の通り、DFly2 はターゲット層 `L51/L55/L59` の圧縮 QSA-MLA sparse KV（`kQsaTopBlocks=512`, 最大 `2,048 tok`）を直接参照するため、64K 実充填でも `bb_ms = 3.30 ms` と定数時間を保つ。
   - **長文で律速するのは `blk.64` (MTP-1) 単体**: `blk.64` は MLA でも QSA でもない **Dense GQA (`H=24, HKV=4, G=6, HD=256, n_rot=64`)** であり、`kc_mtp/vc_mtp` が `pos` に比例して増大する。
2. **248K 語彙 `lm_head` コスト**:
   - `blk.64` の `248,320` 語彙 `lm_head`（`head_ms ≈ 1.71–1.76 ms` Greedy / `2.32–2.38 ms` Sampled）は、DFly2 の `48,128` 語彙ショートリスト（`~0.58 ms`）の約 3 倍だが、`48K` ショートリストを `blk.64` に強制すると語彙外トークン欠落で `mean_tau` が大きく低下する（後述 §2.2）。
3. **V100 の検証スロープ `verify_ms(T)` の急峻さ**:
   - 27B 量子化モデルを単機 V100 に載せているため、`T` 増加に伴う検証時間は平坦ではない（Greedy `+5.36–5.52 ms/T`, Sampled `+7.20–7.59 ms/T`）。このため、H100 や CPU オフロードを前提とする広木（SpecExec `N=128..512` 等）は破綻し、**極小最適木 ($T \le 6\text{–}8$) の精密な 1 ノード選別**が決定的に重要になる。

---

## 2. 即効ボトルネック解消策①：コンテキスト適応ルーター (`FoRE ↔ DFly2`) と KV 同期ハザード

### 2.1 `t_mtp1(pos)` の厳密線形モデルと実効帯域 `5.68%` の発覚
[runs_longctx.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv) の低充填（`prompt=169, n_gen=256`, 平均実 KV $\bar{p}_{\text{lo}} = 297\text{ tok} = 0.297\text{ K}$）と 64K 充填（`prompt=65536, n_gen=32`, $\bar{p}_{\text{hi}} = 65.552\text{ K}$）から `FoRE_1b(p5)` の `mtp1_ms` を厳密フィッティングすると（`pos_K = pos / 1000`）：

$$t_{\text{mtp1}}(\text{pos}_K) = 0.9873 + 0.04260 \cdot \text{pos}_K \text{ ms} \quad (\text{傾き } 42.60\ \mu\text{s/K-tok})$$

（`1M_p5` `p=169` で `mtp1_ms = 1.00 ms` であることから、確保長 `ctx` ではなく**実充填長 `pos` に線形比例**することが実証済み）。
`Q8_0/Q8_0` における `blk.64` KV 読込量は [qsa27b_kernels.cuh:25-29,2463-2562](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L2463-L2562) より：

$$\text{Bytes/tok} = 2 \times \text{HKV} \times \left(\frac{\text{HD}}{32} \times 34\right) = 2 \times 4 \times 272 = \mathbf{2{,}176\text{ B/tok}}\ (2.125\text{ KiB/tok})$$
$$\text{BW}_{\text{eff}} = \frac{2{,}176\text{ B/tok}}{42.60 \times 10^{-9}\text{ s/tok}} = \mathbf{51.08\text{ GB/s}} \quad (\text{V100 理論 900 GB/s の }\mathbf{5.68\%})$$

この極端な帯域低効率の原因は、後述 §3.4 で示す `load_mtp_block_elem<kMtpKvQ8_0>` の 34B 非整列 1-byte スカラロードと 4-tok 毎バリアにある。現行カーネルのまま **`1M` 実充填（`pos_K = 1048.576`）** へ進むと、単一ステップの `mtp_step1` だけで **`45.66 ms`** に達し、ターゲット 27B の verify 全体（`~42 ms`）を超過して完全に破綻する。

### 2.2 解析的クロスオーバー `pos*` (`FoRE 1b (p5)` vs `DFly2 p5`) `[L0: 完全追加学習なし]` / `[L1: キャリブレーションのみ]`
両構成とも QSA インデクサ計算により `verify_ms` が `pos_K` に対し線形増加する（`0.3K → 65.5K` で `+8.4〜8.9 ms`）。[runs_longctx.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv)（行 39, 40, 46, 47, 51, 52）より：
- `DFly2 p5` (Greedy): $T_{\text{DF}}(\text{pos}_K) = 37.327 + 0.1460 \cdot \text{pos}_K\text{ ms}$
- `FoRE 1b (p5)` (Greedy): $T_{\text{FoRE}}(\text{pos}_K) = 40.826 + 0.1814 \cdot \text{pos}_K\text{ ms}$

スループット一致条件 $r \cdot T_{\text{DF}}(\text{pos}^*) = T_{\text{FoRE}}(\text{pos}^*)$（$r = \tau_{\text{FoRE}} / \tau_{\text{DF}}$）を解くと以下のクロスオーバー `pos*` を得る。

| レジーム・$\tau$ 基準 | $r = \tau_{\text{FoRE}}/\tau_{\text{DF}}$ | `--fore-mtp-shortlist` (`48K`) | 理論クロスオーバー `pos*` | 実測との整合・解釈 |
| --- | ---: | --- | ---: | --- |
| **14 問平均 Greedy** (`2.217` vs `1.973`) | `1.1237` | Off (248K `lm_head`) | **`64.4 K-tok`** | 64K 付近で `DFly2 p5` が逆転する実測と完全整合 |
| **14 問平均 Greedy** | `1.0675` (`-5.05%` $\tau$) | On (`-1.13 ms`) | **`5.85 K-tok`** | ショートリストの $\tau$ 低下が `-1.13 ms` 削減を上回り悪化 |
| **32K Greedy** (`2.583` vs `2.247`) | `1.1495` | Off | **`153.5 K-tok`** | 高 $\tau$ 差ドメインでは 100K 超まで `1b` 優位（退避差含む） |
| **32K Sampled `T=1.0`** (`2.695` vs `2.179`) | `1.2368` | Off | **`> 1M` (外挿 `9,051 K`)** | $r \cdot 0.1460 = 0.1806 \approx 0.1814$ ゆえ `1b` が長文でも優位維持 |
| **32K Sampled `T=1.0`** (`-5.92%` $\tau$) | `1.1626` | On (`-1.11 ms`) | **`452.7 K-tok`** | 32K でも `53.15 → 50.74 tok/s` と純減 |

**`--fore-mtp-shortlist` に関する確定的結論**: `runs_longctx.csv` 全 4 対比較（行 11–12, 43–44, 49–50, 53–54）すべてで `head_ms` が `1.11–1.15 ms` 減る一方 `mean_tau` が `5.0%–13.3%` 低下し、**例外なくスループットが低下**（`61.63→60.41`, `53.15→50.74`, `43.77→39.98`）。`blk.64` には full `248K lm_head` を維持すべきである。

### 2.3 ルーター設計と `mtp_kv_only` 省略時の KV 同期ハザード監査 `[L0: 完全追加学習なし]`
最もシンプルかつ安全なコンテキスト適応ルーターは、現行の `mtp_step1` Dense スキャンのまま導入する場合：
- **ルール（`[L1]` 校正閾値）**: Greedy では `pos* ≈ 48K–64K`（より正確にはオンライン実測 EMA 比較 $\frac{\hat{\tau}_{\text{FoRE}}}{T_{\text{FoRE}}(\text{pos})} < \frac{\hat{\tau}_{\text{DF}}}{T_{\text{DF}}(\text{pos})}$、または FlashSpec 型 UCB1 バンディット）、Sampled `T=1.0` では `pos*` を大幅に高く（`>= 256K`）設定し、`pos >= pos*` で `dfly2_round` へ切替。
- **`mtp_kv_only` 省略の厳密な安全性条件（敵対的監査）**:
  1. **単一ターン単調増加かつ不可逆切替**: `pos >= pos*` で一度 `DFly2` へ降りた後、同一セッション内で二度と `FoRE`/`MTP` に戻らない契約であれば、`mtp_kv_only` 省略により **`commit_ms` を `0.66–0.74 ms → 0.17–0.18 ms`（`-0.50 ms/round`）削減**できる。
  2. **破壊シナリオ①（再有効化・バックオフ復帰）**: `pos >= pos*` で `mtp_kv_only` を飛ばすと `kc_mtp[pos* .. pos_cur-1]` に未初期化ホールが生じる。現行 `SpecBackoff`（[qsa27b_engine.cu:3778,3942](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L3778)）が plain 退避中も毎回 `mtp_kv_only` を呼ぶのはホール防止のためであり、Dense `kc_mtp` のまま可逆切替を行うことはできない（可逆にするには §3 のリングバッファ化＋復帰時 `W` トークン再ウォームが必須）。
  3. **破壊シナリオ②（`--serve RESUME` / `StateCheckpoint`）**: [qsa27b_engine.cu:1814-1862,3680-3700](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L1814-L1862) の `state_blob_bytes()` は GDN `S/conv`・QSA `idx_k_pre` 末尾・`d_last_h` のみ保存し、`kc_mtp/vc_mtp` は保存しない。`RESUME` 時（行 `3696`）は `reuse - 1` の 1 トークン分しか `mtp_kv_only` せず `kc_mtp[0..reuse-2]` の完全性を暗黙仮定しているため、`pos >= pos*` で `mtp_kv_only` を止めたリクエストからチェックポイントを保存→別ターンで FoRE 再開するとサイレント破損する。**対策**: チェックポイントメタデータに `mtp_kv_valid_until` を 4 バイト追加し、`reuse > mtp_kv_valid_until` なら自動的に `DFly2` モード固定とする（`[L0]`・数行で完全防止可能）。
  4. **VRAM 回収**: `prompt_len >= pos*` の one-shot リクエストで `blk.64` 自体をロード／確保しない場合は **`2.49 GiB` 節約**、`kc_mtp/vc_mtp` の確保上限を `min(ctx, pos*)`（例 `65,536`）にキャップすれば `blk.64` 常駐のまま **`1.99 GiB` 節約**できる。

---

## 3. 定数時間 Windowed / Sink+Local MTP-1 (`blk.64`) とカーネル改修 vs QSA `snap_top_blocks` 流用

§2 のルーターは「64K 以上で MTP を諦める」防御策だが、**`blk.64` 自体の KV を定数時間・定数メモリ化できれば、64K〜1M 全域で `FoRE 1b` の高 $\tau$（`+12%〜+24%`）と `2.12 GiB` VRAM 回収を両立できる**。

### 3.1 `1M` 確保時の `2.49 GiB` VRAM 消費の完全内訳（実測検証済み）
[qsa27b_engine.cu:595-616,922-939](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L922-L939) および `04_bench_64k_1m_p4.txt:20-27` より、`DFly2`（空き `5.72 GiB`）と `FoRE`（空き `3.23 GiB`）の差 **`2.49 GiB`** は以下に完全一致する：
1. **`blk.64` 重み**（`424,673,280` 要素, `Q6_K/Q8_0` + FP32 norms）: **`0.330 GiB`**（`15.33 - 15.00 GiB`）
2. **`kc_mtp + vc_mtp` (`ctx = 1,048,576`, `Q8_0/Q8_0`)**: $2 \times 4 \times 1{,}048{,}576 \times 272\text{ B} =$ **`2.1250 GiB`** (`2,176.00 MiB`)
3. **MTP スクラッチ**（`T=512`: `mtp_pacc`, `d_mtp_emb/cat/x`, `d_mtp_h_save` 等）: **`0.0407 GiB`** (`41.67 MiB`)
4. **合計**: $0.330 + 2.1250 + 0.0407 = \mathbf{2.496\text{ GiB}} \approx \mathbf{2.49\text{ GiB}}$

### 3.2 MagicDec StreamingLLM + LongSpec Anchor-Offset の `blk.64` 適用 `[L0: 完全追加学習なし]` / `[L2: エンジン大改修]`
**MagicDec** ([arXiv:2408.11049](https://arxiv.org/abs/2408.11049), ICLR '25) は、ドラフター側 KV を **StreamingLLM（Attention Sink $S$ + Sliding Window $W$）** に制限しても、検証側（ターゲット本体）がフルコンテキストを見るため **出力分布の完全無劣化性（100% lossless）を保ったままドラフト KV を $O(1)$ 化できる** ことを証明した。さらに **LongSpec** ([arXiv:2502.17421](https://arxiv.org/abs/2502.17421)) は **Anchor-Offset Indices** により、Sink を `[0..S-1]` に固定しつつウィンドウの RoPE 相対距離を有界化して長文外挿劣化を防ぐ手法を示した。

これを `IKISUGI-phase0` の `blk.64`（`kc_mtp/vc_mtp`）へ適用した場合の定量見積りは極めて劇的である：

| `blk.64` KV 構成 (`Q8_0/Q8_0`) | 総スロット $S+W$ | `kc_mtp+vc_mtp` VRAM (`ctx=1M`) | 1M 時 VRAM 回収量 | 予測 `mtp1_ms` (@64K / @1M) | 予測 64K `FoRE 1b` 速度 (`τ=2.50` 仮定) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **現行 Dense 全長** | `1,048,576` | `2,176.00 MiB` (`2.125 GiB`) | `0` | `3.78 ms` / `45.66 ms` | `41.93–43.77 tok/s` (1M は失速) |
| **Sink+Window (`S=4, W=512`)** | `516` | **`1.07 MiB`** | **`+2.124 GiB`** | **`1.01 ms` / `1.01 ms`** | **`~50.0 tok/s`**（`DFly2 p5` 同等） |
| **Sink+Window (`S=64, W=1024`)** | `1,088` | **`2.26 MiB`** | **`+2.123 GiB`** | **`1.03 ms` / `1.03 ms`** | **`~50.0 tok/s`** |
| **Sink+Window (`S=64, W=2048`)** | `2,112` | **`4.38 MiB`** | **`+2.121 GiB`** | **`1.08 ms` / `1.08 ms`** | **`~49.9 tok/s`**（1M 実充填でも `FoRE` 継続可） |
| **Dense + カーネル最適化 (§3.4)** | `65,536` | `136.00 MiB` (@64K) | `0` (@1M) | **`~1.40 ms` @64K** / `~7.5 ms` @1M | **`~49.5 tok/s`** (@64K 無劣化) |

*(注: `64K` 予測速度は `runs_longctx.csv` 行 52 の `FoRE 1b(p5)` `round_sum_ms = 52.72 ms` から `mtp1_ms` `-2.70 ms` 削減 → `50.02 ms/round` として算出。さらに Sampled `T=1.0` の `@64K` では `τ_FoRE / τ_DF = 1.24×` の差が活きるため、`FoRE 1b (Windowed)` は `DFly2 p5` を **+15〜20%** 上回り続ける。)*

**実装コストは極めて小さい（`[L0]` 相当の局所カーネル変更）**:
- [qsa27b_engine.cu:930-931](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L930-L931) の確保サイズを `ctx` ではなく `C_ring = S + W` に縮小。
- [qsa27b_kernels.cuh:2425-2429](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L2425-L2429) (`k_attn_prep_mtp_quant`) の書込インデックスを `slot = (pos < S) ? pos : (S + ((pos - S) % W))` へ変更。
- `k_mtp_flash_decode_part` のスキャン上限 `n_tot = min(pos + 1, S + W)` に変更するのみ（ソフトマックスは順序不変ゆえリングのラップアラウンド順序を気にせず `[0 .. n_tot-1]` をそのまま走査可能！）。
- さらに `S=64, W=2048` であれば、`prefill` 時（[qsa27b_engine.cu:2088-2091](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2088-L2091)）も **先頭 `S` トークンと末尾 `W` トークンのみ `mtp_kv_only` を実行すればよく**、64K–1M プロンプトのプリフィル時 MTP KV 生成コスト自体も 97% 以上消滅する！

### 3.3 敵対的監査：Windowed RoPE / 精度盲点 vs QSA `snap_top_blocks` 再利用の構造的欠陥
1. **Windowed `blk.64` の RoPE と精度リスク**:
   - **RoPE の扱い**: `blk.64` は部分 RoPE（`n_rot = 64 / 256`, `rope_base = 1e7`）で post-RoPE の `K` を格納する（[qsa27b_kernels.cuh:2415-2426](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L2415-L2426)）。
     - **Unshifted Post-RoPE（ゼロ計算コスト）**: `S` 個のシンクを元の位置 `0..S-1` のまま保持し、ウィンドウ `[pos-W+1..pos]` も実位置 `pos` で回転して保存する。ウィンドウ内の相対距離 `pos - j ∈ [0..W-1]` は **100% 厳密一致**し、シンクとの距離 `pos - j_sink <= 1M` も Qwen3.8 の `rope_base = 1e7` 学習域内。
     - **LongSpec Anchor-Offset RoPE（予備案）**: 万一 256K–1M 付近でシンク距離減衰による $\tau$ 低下が観測された場合のみ、pre-RoPE `K` を保持しウィンドウを `[S .. S+W-1]` へ相対シフトする（ただし post-RoPE 格納より読み出し時回転コストが増えるため、まず Unshifted Post-RoPE を実測ゲートにかけるべき）。
   - **真の精度盲点（敵対的指摘）**: ターゲット最終隠れ状態 `d_last_h` (`x[pos0 - 1]`) は既に 48 GDN + 16 QSA-MLA を経て全 64K–1M 文脈を統合済みだが、**`x[pos0 - 1]` は `anchor_tok` (`pos0`) を見る前に計算されている**。`blk.64` は `anchor_tok` の埋め込みと `d_last_h` を結合して過去 KV を参照する唯一の層であるため、`pos0 - W` より古い長距離インダクション（例：50K トークン前に出現した希少識別子に `anchor_tok` が一致して直後トークンをコピーする Needle-in-a-Haystack 的場面）では 1 語目的中率が低下し得る。ただし：
     - 48 層 GDN + 16 層 MLA の `d_last_h` が既に直前文脈から次語分布の大部分を予測しており、直近 `W=2048` トークン＋シンク `S=64` が局所文法・直近変数名・出力一貫性をカバーする。
     - 長距離コピーが発生する箇所は **§4.3 の SAM-Decoding / SuffixDecoding（全プロンプト長に対し $O(1)$ で完全一致を検索）がゼロコストで補完する**ため、**Windowed `blk.64` + 全長 SAM/Suffix** は互いの盲点を完全に補い合う理想ペアとなる！
2. **なぜ QSA `snap_top_blocks` の `blk.64` 再利用は不採用とすべきか（4 重の構造的欠陥）**:
   - **欠陥①（VRAM 回収ゼロ）**: `snap_top_blocks` は `[0 .. pos]` 全域の任意 4-tok ブロックを指すため、`kc_mtp/vc_mtp` を 1M 全長（`2.125 GiB`）確保し続ける必要があり、最大の旨味である VRAM 回収を完全に失う。
   - **欠陥②（層不一致・クエリ時刻ズレ）**: [qsa27b_engine.cu:708,1459-1473,2479-2485](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L1459-L1473) の通り、`snap_top_blocks[0..2]` は `L51/L55/L59`（`L63` ではない）かつ **前トークン `pos0 - 1`** のクエリで選ばれたブロックであり、`anchor_tok` (`pos0`) に基づく選択ではない。
   - **欠陥③（射影・学習空間の不一致）**: `blk.64` には QSA インデクサ（4 heads × 128 dim）が存在せず、Dense GQA (`H=24, HKV=4`) で学習されている。
   - **欠陥④（ブロック境界テール欠損）**: `kQsaBlock = 4`（[qsa27b_kernels.cuh:15](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L15)）の未完了末尾 `0..3` トークンが `snap_top_blocks` に含まれず、別途マージ経路が必要。

### 3.4 ボーナス `[L2]` 発見：`k_mtp_flash_decode_part` の 5.68% 帯域ボトルネック解消 `[L2: エンジン大改修]`
仮に 32K–64K 域で完全無欠の Dense `blk.64` スキャンを残したい場合でも、[qsa27b_kernels.cuh:2438-2550](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L2438-L2550) には **5–8× の高速化余地** がある：
- 現状 `row_bytes = 8 * 34 = 272 B`（2 バイト整列、`blk[2 + lane]` の 1 バイト個別ロード）を、**スケール分離レイアウト**（`int8[HD]` 連続 256B = `int4` 16B コアレスロード ＋ `half[8]` スケール別配列、合計 272B で VRAM 増ゼロ！）へ変更し、4-tok 毎の `__syncthreads()` を warp-level 集計（`HD=256` を 8 warp でなく 1 warp 8 要素 or `kTile=16` 化）へ削減するだけで、実効帯域は `51 GB/s → 300–450 GB/s` へ跳ね上がり、**64K Dense スキャンでも `2.80 ms → ~0.35–0.45 ms`（合計 `mtp1_ms ≈ 1.35–1.45 ms`）** まで短縮できる。
- **推奨戦略**: まず `[L0]` で **Sink+Window (`S=64, W=2048`)** を試して `2.12 GiB` VRAM 回収と `1.08 ms` 定数化の両獲りを狙い、もし長文 Needle 評価で精度低下が許容外なら `[L2]` の帯域最適化 Dense（または 64K 未満は最適化 Dense、64K 以上は Windowed）へ進む。

---

## 4. ゼロ学習デュアルドラフト融合・検索支援ドラフティング・無偏マルチドラフト検証

### 4.1 `32K Sampled (T=1.0)` 崩壊の完全解明と Sequoia / RRSw 無偏 2 枝検証 `[L0: 完全追加学習なし]`

#### 4.1.1 コード行単位での崩壊証明
[runs_longctx.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv) 行 46–49（`32K_p5`, `T=1.0, top_k=20, top_p=0.95`）：
- `FoRE_1b(p5)`: **`57.83 tok/s` (`tau = 2.695`)**, `backoff = 0`
- `FoRE_2a-mtp(p5)`: **`53.15 tok/s` (`tau = 2.583`)**, `forks = 11/96`, `backoff = 8`
- `FoRE_2a(p5)`: **`48.04 tok/s` (`tau = 2.521`)**, `forks = 27/96`, **`a_hits = 1`, `b_hits = 18`, `misses = 8`**, `backoff = 16`

[qsa27b_engine.cu:2616-3086](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2616-L3086) および [sampler.cu:944-1121](file:///home/ryu/projects/IKISUGI-phase0/engine/src/kernels/cuda/sampler.cu#L944-L1121) の精査により、2 つの実装上の根本原因が確定した：
1. **`FoRE 2a-mtp` の非分岐 85/96 ラウンドでの確率結合喪失**:
   - `FoRE 1b`（行 `2620, 2989`）は `mtp_step1(..., do_sp=true, sampled=true, d_spec_qrows)` で $c_1 \sim Q_{\text{mtp}}$ を抽出し、`sample_tokens_spec` により最大結合受理率 $\alpha_{\text{root}}^{\text{1b}} = \sum_v \min(P(v), Q_{\text{mtp}}(v)) = 1 - \mathrm{TV}(P, Q_{\text{mtp}})$ を達成する。
   - 一方 `FoRE 2a-mtp`（行 `2678`）は `sampled=true` でも `mtp_step1(pos0, true, false, false, nullptr, ...)` と **決定的 raw-logit top-1/top-2 をハードコード**し、行 `2919, 2989` により **全 96 ラウンド（分岐していない 85 ラウンドも含む！）** が Appendix A.5 の 2 段階検証（行 `3006-3028`）へ落ちる。その結果、非分岐 85 ラウンドのルート受理率が $1 - \mathrm{TV}(P, Q_{\text{mtp}})$（高エントロピーでも ~0.85–0.92）から単なる点質量一致率 **$P(m_{\text{tok1}})$** へ激減している！
2. **`FoRE 2a` の独立抽出衝突による Branch A 壊滅 (`1/27 = 3.7%`)**:
   - 分岐時、`FoRE 2a`（行 `2817`）は `cand_a[1]` を $Q_{\text{dfly2}}$ から確率抽出し、行 `2854` は `cand_b[1]` を MTP 決定的 argmax とする。ところが行 `3015` で $Y_0 \sim P_{\text{target}}$ を `cand_a[1]` と **完全独立** に引いて直接一致比較するため、Branch A 的中率が最大結合 $\sum \min(P, Q_{\text{dfly2}})$ から衝突確率 $\sum_v P(v) Q_{\text{dfly2}}(v) \ll \max_v P(v)$ へ暴落し、実測 **`a_hits = 1 / 27 (3.7%)`** を引き起こした。

#### 4.1.2 厳密数理チェック：決定的 vs 確率的マルチドラフト検証の理論上限
- **ケース①（固定の決定的候補ペア $x_A \neq x_B$）**:
  任意の無偏検証器は周辺分布 $Y_0 \sim P$ を保つ必要があるため、$x_A, x_B$ が定数である限り $\mathbb{P}(Y_0 \in \{x_A, x_B\}) = P(x_A) + P(x_B)$ が **全無偏検証器の唯一かつ理論上限** であり、最適輸送（OT）でもこれを超えられない。ゆえに **$T=1.0$ で高エントロピーな分布では、決定的 2 枝 $(m_1, m_2)$ は 1 枝確率結合 (`1b`) に原理的に劣る**（例: $P = Q = (0.35, 0.25, 0.20, 0.10, 0.10)$ なら決定的 2 枝は `0.60`、1 枝 `1b` は `1.00`）。
- **ケース②（確率的ドラフトペア $(X_A, X_B) \sim Q_{\text{joint}}$, $X_A \neq X_B$）**:
  **RRSw（非復元再帰棄却サンプリング：[arXiv:2401.06706](https://arxiv.org/abs/2401.06706)）** および **Sequoia 検証（[arXiv:2402.12374](https://arxiv.org/abs/2402.12374)）**、さらに理論最適下限を与える **SpecTr（[arXiv:2310.15141](https://arxiv.org/abs/2310.15141)）・SpecHub（[arXiv:2411.05289](https://arxiv.org/abs/2411.05289)）・Optimal MDSD（[arXiv:2502.18779](https://arxiv.org/abs/2502.18779), ICLR '25）** に基づき、以下を実装する：
  1. **ドラフト段階（非復元抽出）**:
     - Branch A ルート：$X_A \sim Q_1$（例: $Q_{\text{mtp}}$、既存の `spec_draft_sample` そのまま、`d_spec_qrows[0]` へ格納）。
     - 分岐条件成立時（例: `q_max < fore_fork_p1` — 実現値 $X_A$ に依存させず分布 $Q_1$ の統計量のみで判定することで無偏性を厳密保証！）：$Q_1$ から $X_A$ を除いて再正規化した分布 $Q_2(v) = \frac{Q_1(v)\mathbf{1}_{v \neq X_A}}{1 - Q_1(X_A)}$（または $Q_{\text{dfly2}}$ から $X_A$ を除いた分布）から Branch B ルート $X_B \sim Q_2$ を抽出（`d_spec_qrows_b[0]` へ格納）。
  2. **検証段階（ルート 2 段非復元棄却サンプリング、既存 `sampler.cu` 拡張 ~40 LOC）**:
     - Step 1: $u_1 \sim U[0,1)$ で $u_1 < \min(1, P(X_A)/Q_1(X_A))$ なら **Branch A 受理**。
     - Step 2: 棄却時は残差ターゲット $P^{(1)}(v) = \frac{[P(v) - Q_1(v)]_+}{1 - \alpha_1}$ を計算（既存 `spec_verify_merge_kernel` [sampler.cu:1064-1079](file:///home/ryu/projects/IKISUGI-phase0/engine/src/kernels/cuda/sampler.cu#L1064-L1079) の `rw[i]` そのもの！）。`len_b > 0` なら $u_2 \sim U[0,1)$ で $u_2 < \min(1, P^{(1)}(X_B)/Q_2(X_B))$ を判定し、受理なら **Branch B 受理**。
     - Step 3: 両枝棄却時は第 2 残差 $P^{(2)}(v) = \mathrm{norm}([P^{(1)}(v) - Q_2(v)]_+)$ から抽出（`48K` 外の全 `248K` 語彙も厳密に回復）。
  3. **厳密な受理率保証**:
     $$\mathbb{P}_{\text{RRSw}}(\text{root hit}) = \alpha_1 + \sum_v \min\!\Big([P(v) - Q_1(v)]_+,\; (1 - \alpha_1) Q_2(v)\Big) \ge \alpha_1 = \alpha_{\text{root}}^{\text{1b}}$$
     - 非分岐時は **`FoRE 1b` と bit-exact に同値**（`53.15 → 57.83+ tok/s` を即座に回復）。
     - 分岐時は **`FoRE 1b` を厳密上回り**、かつ Optimal Transport 上限 $\sum_v \min(P(v), \mathbb{P}(v \in \{X_A, X_B\}))$ の $(1 - 1/e)$ 以上（2 枝・高整合 $Q_1$ 下ではほぼ上限一致）を $O(k)$（$k \le 64$）の 1 warp 演算で達成する。

### 4.2 ゼロ学習デュアルドラフト確率混合（MTP-1 248K + DFly2 slot-1 48K）`[L0: 完全追加学習なし]` / `[L1: キャリブレーションのみ]`
- **バッファとカーネルコスト**: [qsa27b_engine.cu:990](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L990) の `logits` は `kMaxVerify = 8` 行（`7.58 MiB`）確保済みでドラフト時は row 0 のみ使用中のため、`logits + vocab_size`（row 1）が空き領域としてそのまま使える。248K + 48K の softmax・`d_draft_d2t` 散布混合の純カーネル時間は `1.6–2.6 MB` 帯域アクセスのみゆえ **`< 0.03 ms` (`10–30 µs`)**。
- **数値的制約（生ロジット加算禁止）**: `mtp_step1` は `M.shared_head_norm(d_mtp_x)`（行 `2531`）、`DFly2` は `m->out_norm(dh)`（行 `2170`）を通るためロジットのスケールと分配関数オフセットが異なる。**確率空間での線形混合**
  $$P_{\text{mix}}(v) = w \cdot P_{\text{mtp}}(v) + (1 - w) \cdot P_{\text{dfly}}(v) \quad (v \notin \text{48K} \text{ では } P_{\text{dfly}}(v) = 0)$$
  を用いることで、`200,192` 語のショートリスト外語彙を `log(0)` 崩壊させずに安全に統合できる（かつ Sampled モードでも $P_{\text{mix}}$ をそのまま `qrow` として `sample_tokens_spec` へ渡せば **100% 無劣化**！）。
- **隠れコストと発動ゲート**: 現行 `FoRE 1b`（行 `2644`）は DFly2 の `s=1` をスキップしているため、`DFly2 s=1` を追加実行すると **`+0.45 ms`**（`refine_slot_mla(1) + draft_head`）がかかる。`mtp1` は単独で `DFly2` より圧倒的に高精度（退避 `-72%`）なため常時混合は逆効果だが、**`m_p1 < 0.50` の迷い局面限定（全体の ~15–25%）** で実行すれば平均コスト **`+0.07–0.11 ms/round`** で済み、`T=6→8` 分岐（`+5.5〜11.9 ms`）の 1/50 のコストで独立 3 層 + `L51/55/59` のセカンドオピニオンを得られる。`[L1]` キャリブレーションで最適 $w \in [0.65, 0.85]$ を探索し、`m_p1 < 0.50` 局面で `Δτ > 0.025 tok/call` を超えるかをゲート判定する。

### 4.3 ゼロ GPU コスト検索支援ドラフティング：SAM-Decoding / SuffixDecoding + Graft `[L0: 完全追加学習なし]`
2024–2026 年のゼロ学習領域で最大のブレークスルーは、**モデル非依存の $O(1)$ サフィックス検索とニューラルドラフターのハイブリッド化**である：
- **SAM-Decoding**（[arXiv:2411.10666](https://arxiv.org/abs/2411.10666), [hyx1999/SAM-Decoding](https://github.com/hyx1999/SAM-Decoding)）: プロンプト＋生成履歴上の動的 **Suffix Automaton (SAM)**（＋任意の静的ドメイン SAM）により、毎ステップ最長一致サフィックスを **$O(1)$ 償却時間（CPU 上 数 µs・GPU VRAM 0 B）** で探索。EAGLE-2 とハイブリッド化してさらに `+3.28%–11.13%` 加速。
- **SuffixDecoding**（[arXiv:2411.04975](https://arxiv.org/abs/2411.04975), NeurIPS Spotlight, [snowflakedb/ArcticInference](https://github.com/snowflakedb/ArcticInference)）: 経験頻度付き Suffix Tree で適応長ドラフトを生成。SWE-Bench 等のエージェント／コード編集で最大 `5.3×`（EAGLE-2/3 比 `2.8×`）。vLLM Model Runner V2 にも標準統合済み。
- **Graft（"Draft Less, Retrieve More"）**（[arXiv:2605.20104](https://arxiv.org/abs/2605.20104)）: 学習不要・完全無劣化の **「Prune-then-Graft」** 枠組み。ニューラルドラフターの低確信度テールノードを枝刈りし、空いた検証スロットへ検索トークンを接ぎ木することで、Qwen3-235B で EAGLE-3 比 **`+21.8%`**、長文 64K Qwen3-14B で EAGLE3-64K 比 **`+16.6%`** を達成。
- **TokenSwift**（[arXiv:2502.18890](https://arxiv.org/abs/2502.18890)）: 100K 級超長文 CoT での $n$-gram 再利用（`>3×`）。

**`IKISUGI-phase0` (`FoRE`) への具体的移植設計（GPU ドラフト時間 `0.00 ms`）**:
1. **CPU 側動的 SAM / Suffix Tree（~200 LOC C++）**: プロンプト（64K–1M 全長！）および直近セッション出力を逐次インデックス（`64K` トークンでもノード数 `<= 128K`, ホスト RAM 数 MB）。`wait_async_gdn()` / GPU 実行中に CPU 側で非同期並列検索できるため **実質レイテンシ `0 ms`**。
2. **2 つの発動モード（いずれも完全無劣化）**:
   - **モード A（高確信バイパス）**: SAM 一致長 $l_{\text{match}} \ge 4$ かつ経験継続確率が高い場合（コード編集・RAG 引用・数式展開の反復・長文 Needle コピー）、**DFly2 バックボーン（`~3.0 ms`）＋ refine（`~1.8 ms`）＋ MTP-1（`1.0–3.8 ms`）を丸ごとスキップ**し、SAM 候補 `4–5` トークンを直接線形 verify へ投入（**1 ラウンドあたり `-5〜8 ms` 削減**、かつ §3.3 の Windowed `blk.64` の長距離コピー盲点を完全補完！）。
   - **モード B（Graft 型 Branch B 接ぎ木）**: 通常時は `FoRE 1b` で Branch A を作りつつ、SAM が `cand_a[1]` と異なる高頻度サフィックスを提案し、かつ `m_p1 < 0.60` なら、DFly2 の弱い末尾（`s=4,5`）を枝刈りして空いた 1–2 スロットに **SAM 列を `0 ms` ドラフトコストで Branch B として接ぎ木**（`T` 増加を `0〜+1` に抑えるため、従来の DFly2 Branch B より損益分岐が圧倒的に低い）。
   - **Sampled モード無劣化性**: SAM 提案は確率 `1` の点質量（または Suffix Tree の経験分布 $Q_{\text{sam}}$）として、§4.1 の RRSw にそのまま投入でき、完全に無偏・無劣化。

---

## 5. EAGLE-2/3・OPT-Tree・Sequoia・TreeWY による動的木最適化と将来ロードマップ

### 5.1 V100 実測 `verify_ms(T)` 曲線と分岐損益分岐点の厳密計算 `[L1: キャリブレーションのみ]`
[runs_longctx.csv](file:///home/ryu/projects/IKISUGI-phase0/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv) に対する最小二乗回帰（`avg_T = 1 + drafted/rounds`, `MTP_Q8` 除外）より、V100 上の真の限界検証コストが判明した：
- **`32K_p5` Greedy**: $\text{verify\_ms}(T) = 17.51 + \mathbf{5.36} \cdot T$（`p4`: $16.79 + \mathbf{5.52} \cdot T$）
- **`32K_p5` Sampled**: $\text{verify\_ms}(T) = 7.95 + \mathbf{7.59} \cdot T$（`p4`: $9.79 + \mathbf{7.20} \cdot T$）

**重大な実装ギャップの発見**: [qsa27b_engine.cu:658,2021-2038](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L658) の `kInitVerMs` は `2.0–2.5 ms/T`（`36.5→38.5→41.0→43.5`）を仮定しており、**実際の V100 限界コストを 2 倍超も過小評価**している。原因は：
1. `T >= 5` で `prep()`（行 `1175-1182`）・`mm_head()`（行 `1225-1231`）が融合 `native_quantize_q8_1_il` 経路から外れ 2 カーネル起動へ分裂する。
2. ツリー検証時の `k_gdn_tree_verify`（行 `1288`）が `dim3(HV=48, 2) = 96 CTA` を起動し、V100 の `80 SM` を超過して **2-wave 実行**になる。
3. Sampled 時は `sampler_split_part_kernel`（`61 × T` ブロック）と 2 回目の GPU–CPU 同期（行 `3018`）が乗る。

ベースライン `FoRE 1b (p5)`（$\tau_0 / C_0$）に対し、分岐が純増となる必要期待トークン増分 $E[\Delta\tau]^* = (\tau_0 / C_0) \cdot \Delta C$ を算出すると、現行 2 分岐の敗因と黒字化条件が一目瞭然となる：

| ベースライン (`FoRE 1b p5`) | 分岐遷移 ($\Delta C$) | `kInitVerMs` 仮定 (`2.5 ms/T`) | **V100 実測 (`5.5 ms/T` G / `7.2 ms/T` S)** | 14 問実測リターン (`domain_summary.csv`) |
| --- | --- | ---: | ---: | --- |
| **14 問平均** (`55.75 tok/s`) | `2a-mtp`: `T=6→8` (`len_b=2`, `+2 ver, +2 df`) | `+0.330 tok` (`5.92 ms`) | **`+0.665 tok`** (`11.92 ms`) | `107/339 = +0.316` (**大幅赤字**) |
| **14 問平均** | `2a-mtp`: `T=5→7` (`len_b=2`, `+2 ver, +1 df`) | `+0.277 tok` (`4.96 ms`) | **`+0.639 tok`** (`11.46 ms`) | `+0.316` (**赤字**) |
| **14 問平均** | **`2a-mtp`: `T=5→6` (`len_b=1`, `+1 ver, 0 df`)** | `+0.112 tok` (`2.00 ms`) | **`+0.307 tok`** (`5.50 ms`) | `98/339 = +0.289` (**ほぼ均衡！ゲート厳格化で黒字化**) |
| **14 問平均** | `2a`: `T=5→7` (`len_b=2` + `mtp1/head 2.4 ms`) | `+0.410 tok` (`7.36 ms`) | **`+0.773 tok`** (`13.86 ms`) | `373/618 = +0.604` (**赤字**) |
| **32K Greedy** (`63.18 tok/s` pure) | `2a-mtp`: `T=6→8` / `T=5→6` (`len_b=1`) | `+0.374` / `+0.126` | **`+0.753`** / **`+0.348 tok`** | — |
| **32K Sampled** (`58.18 tok/s` pure) | `2a-mtp`: `T=6→8` / `T=5→6` (`len_b=1`) | `+0.344` / `+0.116` | **`+0.893`** / **`+0.419 tok`** | RRSw 導入＋`len_b=1` で初めて黒字圏 |

### 5.2 OPT-Tree / EAGLE-2 / Sequoia 型動的剪定と `len_b <= 1..2` キャップ `[L0]` / `[L1]`
上の損益分岐表が示す通り、V100 の `verify_ms(T)` 上では以下の 3 段階剪定が即効性を持つ：
1. **`[L1]` `kInitVerMs` 校正と線形／ツリー別 `ema_ver_ms` 分離**:
   - [qsa27b_engine.cu:658](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L658) の初期テーブルを V100 実測曲線（Greedy/Sampled 別・線形/ツリー別）に更新し、さらに `should_stop_after_draft_slot`（行 `2021-2038`）が「分岐追加による `ema_ver_ms_tree[T] - ema_ver_ms_lin[T_a]` の段差（2-wave ペナルティ）」を正確に織り込むようにする。
2. **`[L0]` OPT-Tree / EAGLE-2 累積確信度による `len_b` 動的キャップ (`len_b <= 1..2`)**:
   - **EAGLE-2**（[arXiv:2406.16858](https://arxiv.org/abs/2406.16858)）・**OPT-Tree**（[arXiv:2406.17276](https://arxiv.org/abs/2406.17276)）・**CM-ASD**（[arXiv:2508.15371](https://arxiv.org/abs/2508.15371)）の統一原理に従い、各ノード $i$ の周辺期待獲得トークン量 $V_i = \prod_{j \in \text{Path}(i)} c_j$（特に Branch B のスロット $s$ では $V_{B,s} = m_{p2} \cdot \prod_{k=2}^{s} d_{p,B,k}$）を、現在のスロット追加コストの損益分岐閾値 $\theta_{\text{add}} = \frac{\tau_0}{C_0} (\Delta t_{\text{ver}} + \Delta t_{\text{draft}})$ と直接比較する。
   - 数値例：Branch B の 1 語目（`len_b = 1`）は追加 DFly2 スロット `0` かつ `m_tok2` は既に計算済みなので $\Delta C \approx 5.5\text{ ms}$ → **`m_p2 >= 0.35` かつ `m_p1 <= 0.45`（トップ 2 拮抗局面）でのみ `len_b = 1` 分岐を発動**すれば、分岐時期待リターンが `+0.35〜0.45 tok/fork > 0.307` となり **確実に黒字化**する！
   - さらに `len_b = 2` は $m_{p2} \cdot d_{p,B,2} \ge 0.33$（例: $m_{p2} \ge 0.45$ かつ $d_{p,B,2} \ge 0.75$）の超高確信継続時のみ許可し、現行の `max_b = 3` を廃止して **`len_b <= 2`（基本 `1`）へ厳格キャップ**する。
   - **分岐時の `T` 予算スワップ（ゼロ追加 verify 戦略）**: Branch A の末尾（例: `s=5`, $V_{A,5} = 0.18$）を捨てて Branch B の `s=1`（$m_{p2} = 0.38$）へ置換すれば、総トークン数 $T$ を増やさず（$\Delta T = 0$！）に期待受理長を $+0.20$ 押し上げられる（ただし線形→ツリー切替の `k_gdn_tree_verify` 2-wave 差額 $\Delta t_{\text{tree}}$ だけは超える必要あり）。
3. **`[L1]` Sequoia ハードウェア適応 DP 木サイズ決定**:
   - **Sequoia**（[arXiv:2402.12374](https://arxiv.org/abs/2402.12374)）の 20 行 DP を V100 実測 `T_verify(N)` とドメイン別位置受理率 $\alpha_d$ 上でオフライン実行し、コンテキスト帯（`8K / 32K / 64K / 256K`）とデコードモード（`Greedy / Sampled`）ごとの最適 $(T^*, \text{depth}_A^*, \text{depth}_B^*)$ テーブルを自動生成する。

### 5.3 `[L2]` エンジン大改修：TreeWY（GDN 広木検証）と FlashSpec $O(1)$-SRAM 検証
1. **TreeWY（[arXiv:2608.20961](https://arxiv.org/abs/2608.20961), 2026）— GDN ハイブリッド木検証の決定打 `[L2: エンジン大改修]`**:
   - 現行 `IKISUGI-phase0` の `G2` 案（`k_gdn_tree_verify`, `HV × 2 = 96 CTA`）は 2 枝でレジスタスピル 0・状態スナップショット不要という優秀な実装だが、V100 の `80 SM` に対し 2 枝時点で既に 2-wave 化し、3 枝以上の木（$K \ge 3, T = 8\text{–}16$）では CTA 数とリプレイ計算が線形爆発する。
   - **TreeWY** は Gated Delta Rule の木構造 WY 表現を用い、**単一の三角行列解法（triangular solve）** で全ツリーノード出力を並列計算し、軽量な擬似値行列のみ保持してコミット時のみ勝者パスの再帰状態 $S_{\text{commit}}$ を 1 回だけ再構築する。これにより、将来の `T > 8`・多枝 FoRE（例：MTP top-2 + DFly2 + SAM の 3–4 枝木）や QSA-MLA WMMA verify との並列拡張がメモリ・帯域両面で成立する。
2. **FlashSpec 型 $O(1)$-SRAM 融合検証カーネル（[Mattral/FlashSpec](https://github.com/Mattral/FlashSpec)）`[L2: エンジン大改修]`**:
   - 現行 Sampled 検証は `248,320` ロジット全体に対する `sampler_split_part_kernel`（`61 × T` ブロック）＋中間 `int2` 書き出し＋merge＋GPU–CPU 同期 2 回を要し、Sampled の限界検証コストを `5.36 → 7.59 ms/T`（`+2.23 ms/T`！）へ押し上げている。
   - `draft_tok` のみ選択参照＋オンライン softmax 1 パス走査＋非復元 RRSw 判定を融合することで、Sampled モードの検証オーバーヘッドを Greedy 水準へ近づけられる。
3. **`native_quantize_q8_1_il` の `T <= 8` 対応拡張 `[L2: エンジン大改修]`**:
   - §5.1 で発覚した `T >= 5` での融合量子化フォールバック（`qsa27b_engine.cu:1175-1182, 1225-1231`）を `T <= 8` まで拡張すれば、分岐時の `verify_ms(T)` 傾き自体を引き下げ、2 分岐の損益分岐点を大幅に改善できる。

### 5.4 `[L3]` モデル大改修：次期 DFly2（Phase 6 / 7）への先端学習技術移植 `[L3: モデル大改修]`
`PROPOSAL_DFLY2_PHASE5.md`（DFly2 Phase 6 / Stage 3）の延長線上にある次期モデル改修では、以下の 3 研究を統合すべきである：
1. **EAGLE-3（[arXiv:2503.01840](https://arxiv.org/abs/2503.01840), NeurIPS '25）の 2 大革新**:
   - **多層特徴融合（Low / Mid / High 隠れ状態の結合）**: 現行 DFly2 は最終層 `d_last_h`（`L63`）＋ `L51/L55/L59` KV を参照するが、低・中・高層（例: `L15, L39, L63`）の隠れ状態融合により意味・構文・表層の全情報をドラフターへ供給できる。
   - **Training-Time Test（学習時マルチステップ自己展開）**: 推論時の自己回帰誤差蓄積を学習時に再現し、特徴回帰損失を廃して直接トークン分布（CE/KL）を監督。EAGLE-2 比 `~1.4×`、最大 `5.6×–6.5×` を達成。
2. **HASS（[arXiv:2408.15766](https://arxiv.org/abs/2408.15766), ICLR '25）の蒸留・文脈整合**:
   - Top-$k$ ランキング重視の *Harmonized Objective Distillation* と推論文脈整合（*Harmonized Context Alignment*）により、推論コスト増ゼロで EAGLE-2 比 `+8%–20%`。DFly2 の `slot 2..5` 受理率（特に `FoRE 1b` 可視プレフィックス学習 `L=1` 条件付き）を底上げする。
3. **DFlash（[arXiv:2602.06036](https://arxiv.org/abs/2602.06036), ICML '26, [z-lab/dflash](https://github.com/z-lab/dflash)）型 1-Pass ブロック拡散化**:
   - DFly2 の直列 `refine_slot_mla`（`s=2..5`, 合計 `~1.8–2.5 ms`）を、ターゲット KV 条件付き非因果ブロック拡散の **単一フォワードパス** へ置き換える系譜（実際、vLLM/SGLang/llama.cpp で Qwen3/3.5 向けに普及中）。`blk.64` の `c1` を可視アンカーとして 1 パスで `slot 2..5` を並列生成できれば、ドラフト遅延の直列律速を完全に解消できる。
4. **Lossy（非無劣化）検証の位置づけ（デフォルト非推奨・オプトイン限定）**:
   - **Judge Decoding**（[arXiv:2501.19309](https://arxiv.org/abs/2501.19309), ICLR '25 Oral, `[L3]`）：ターゲット埋め込み上の線形判定器で意味的等価トークンを受理（最大 `9×`, 平均 ~20 tok/step）。
   - **DIVERSED**（[arXiv:2604.07622](https://arxiv.org/abs/2604.07622), AISTATS '26, `[L1/L3]`）：動的混合分布 $(1-\alpha)P + \alpha Q$ で検証。
   - **Medusa Typical Acceptance**（[arXiv:2401.10774](https://arxiv.org/abs/2401.10774), `[L0]`）：エントロピー依存閾値で受理。
   - **警告**: `IKISUGI-phase0` は厳密パリティ（`17,920/17,920` 完全一致＋無偏サンプル）を中核価値としており、また DFly2 の `48K` ショートリストを DIVERSED で混ぜると語彙外 `200K` トークンの確率質量が毀損する。これらは **厳格なオプトイン実験モード専用** とし、標準経路は 100% 無劣化を死守すべきである。

---

## 6. 2024–2026 先端手法・OSS 網羅比較マトリクス（V100 `IKISUGI-phase0` 適用評価）

| 手法名 | 年 / 会議 | 検証済み URL (arXiv / GitHub) | 改修レベル | 無劣化? | V100 `IKISUGI-phase0` での定量インパクト見積り・適用先 | 優先度 |
| --- | --- | --- | :---: | :---: | --- | :---: |
| **コンテキスト適応ルーター (`FoRE↔DFly2`)** | 本監査 | [qsa27b_engine.cu](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L2569) | **`[L0]` / `[L1]`** | **Yes** | `64K` Greedy: **`41.93 → 50.73 tok/s` (+21.0%)**、`1M` で最大 `+1.99–2.49 GiB` VRAM 回収 | **P0** |
| **RRSw / Sequoia 非復元 2 枝無偏検証** | 2024 / NeurIPS '24 | [arXiv:2401.06706](https://arxiv.org/abs/2401.06706) · [arXiv:2402.12374](https://arxiv.org/abs/2402.12374) · [Sequoia](https://github.com/Infini-AI-Lab/Sequoia) | **`[L0]`** | **Yes** | `32K Sampled`: `2a-mtp` **`53.15 → 58.0+ tok/s` (+9%+)**、`2a` の `a_hits 3.7%` 崩壊を根絶 | **P0** |
| **MagicDec + LongSpec Windowed `blk.64`** | 2025 / ICLR '25 | [arXiv:2408.11049](https://arxiv.org/abs/2408.11049) · [arXiv:2502.17421](https://arxiv.org/abs/2502.17421) · [MagicDec](https://github.com/Infini-AI-Lab/MagicDec) · [LongSpec](https://github.com/sail-sg/LongSpec) | **`[L0]`** | **Yes** | `blk.64` (`S=64, W=2048`): `1M` VRAM **`-2.121 GiB`**、`mtp1_ms` `3.78→1.08 ms @64K` / `45.7→1.08 ms @1M` | **P0** |
| **OPT-Tree / EAGLE-2 動的剪定 + `kInitVerMs` 校正** | 2024 / EMNLP / TACL | [arXiv:2406.16858](https://arxiv.org/abs/2406.16858) · [arXiv:2406.17276](https://arxiv.org/abs/2406.17276) · [arXiv:2508.15371](https://arxiv.org/abs/2508.15371) | **`[L0]` / `[L1]`** | **Yes** | `len_b <= 1..2` + `--fore-fork-p1 0.45` + V100 `ema_ver_ms` 校正で `2a-mtp` 赤字解消 (`+1–3 tok/s`) | **P0** |
| **SAM-Decoding / SuffixDecoding + Graft** | 2024–2026 / NeurIPS | [arXiv:2411.10666](https://arxiv.org/abs/2411.10666) · [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) · [arXiv:2605.20104](https://arxiv.org/abs/2605.20104) · [SAM](https://github.com/hyx1999/SAM-Decoding) · [Arctic](https://github.com/snowflakedb/ArcticInference) | **`[L0]`** | **Yes** | GPU コスト `0 ms`・VRAM `0 B`；コード/RAG/反復 CoT で **`+10%–50%+`**、Windowed `blk.64` 長距離コピー盲点を補完 | **P1** |
| **不確実性ゲート確率混合 (`P_mix`)** | 本監査 | [qsa27b_engine.cu](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_engine.cu#L990) | **`[L0]` / `[L1]`** | **Yes** | `m_p1 < 0.50` 限定で `+0.07–0.11 ms/round`、分岐(`+5.5–11.9 ms`)比 1/50 コストのタイブレーカー | **P1** |
| **SpecTr / SpecHub / Optimal MDSD** | 2023–2025 / NeurIPS / ICLR | [arXiv:2310.15141](https://arxiv.org/abs/2310.15141) · [arXiv:2411.05289](https://arxiv.org/abs/2411.05289) · [arXiv:2502.18779](https://arxiv.org/abs/2502.18779) | **`[L0]`** | **Yes** | 3 枝以上拡張時に RRSw 比 `+0.02–0.16 tok/step`（2 枝では RRSw で十分近接） | **P2** |
| **TokenSwift ($n$-gram 再利用)** | 2025 / arXiv | [arXiv:2502.18890](https://arxiv.org/abs/2502.18890) · [TokenSwift](https://github.com/bigai-nlco/TokenSwift) | **`[L0]`** | **Yes** | 超長文 CoT 反復式で SAM/SuffixDecoding と統合実装可能 | **P1** |
| **SpecBranch / FlashSpec UCB1 バンディット** | 2026 / ICLR '26 | [arXiv:2506.01979](https://arxiv.org/abs/2506.01979) · [FlashSpec](https://github.com/Mattral/FlashSpec) | **`[L0]` / `[L1]`** | **Yes** | `{FoRE 1b, DFly2, SAM, FoRE+SAM}` のオンライン自動切替（`pos`・ドメイン変動に自動追従） | **P1** |
| **PLD / REST** | 2023 / OSS / arXiv | [PLD](https://github.com/apoorvumang/prompt-lookup-decoding) · [arXiv:2311.08252](https://arxiv.org/abs/2311.08252) | **`[L0]`** | **Yes** | SAM/SuffixDecoding の下位互換。50 LOC プロトタイプ用 | **P2** |
| **`k_mtp_flash_decode_part` 帯域最適化 + `il` `T<=8` 拡張** | 本監査 | [qsa27b_kernels.cuh](file:///home/ryu/projects/IKISUGI-phase0/engine/src/qsa27b/qsa27b_kernels.cuh#L2438-L2550) | **`[L2]`** | **Yes** | Dense `blk.64` 帯域 `51→350+ GB/s` (`3.78→1.4 ms @64K`)、`T=5..8` 検証傾き圧縮 | **P1** |
| **TreeWY (GDN 木構造 WY 検証)** | 2026 / arXiv | [arXiv:2608.20961](https://arxiv.org/abs/2608.20961) | **`[L2]`** | **Yes** | GDN 48 層の `96 CTA` 2-wave 化・多枝拡張障壁を解消（広木 `K>=3, T>8` の前提基盤） | **P2** |
| **FlashSpec $O(1)$-SRAM 248K 検証カーネル** | 2026 / Preprint | [Mattral/FlashSpec](https://github.com/Mattral/FlashSpec) | **`[L2]`** | **Yes** | Sampled 検証傾き `7.59 → ~5.8 ms/T` へ圧縮（`248K` 語彙 HBM トラフィック削減） | **P2** |
| **EAGLE-3 / HASS / SpecForge** | 2025–2026 / ICLR / NeurIPS | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) · [arXiv:2408.15766](https://arxiv.org/abs/2408.15766) · [arXiv:2603.18567](https://arxiv.org/abs/2603.18567) | **`[L3]`** | **Yes** | 次期 DFly2 学習：多層融合 + Training-Time Test + Top-k 蒸留で `slot 2..5` 受理率底上げ | **P2** |
| **DFlash (1-pass ブロック拡散ドラフター)** | 2026 / ICML '26 | [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) · [z-lab/dflash](https://github.com/z-lab/dflash) | **`[L3]` / `[L2]`** | **Yes** | DFly2 の直列 `refine_slot` を 1 パス並列化（`c_ms` `~1.0–1.5 ms` 短縮 + 高 $\tau$） | **P2** |
| **TriForce / ShadowKV / QuantSpec** | 2024–2025 / COLM | [arXiv:2404.11912](https://arxiv.org/abs/2404.11912) · [arXiv:2410.21465](https://arxiv.org/abs/2410.21465) · [arXiv:2502.10424](https://arxiv.org/abs/2502.10424) | **`[L2]`** | Yes / 近似 | ターゲットが既に GDN+MLA 圧縮済みかつ V100 は INT4 TC 非搭載のため ROI 低（思想のみ `blk.64` へ転用） | **低** |
| **Lookahead / Draft&Verify / LayerSkip / SpecExec** | 2024 / ICML / ACL / NeurIPS | [arXiv:2402.02057](https://arxiv.org/abs/2402.02057) · [arXiv:2309.08168](https://arxiv.org/abs/2309.08168) · [arXiv:2404.16710](https://arxiv.org/abs/2404.16710) · [arXiv:2406.02532](https://arxiv.org/abs/2406.02532) | **`[L0]`–`[L3]`** | **Yes** | V100 単機 27B では検証計算飽和が早く、既存の `blk.64` + DFly2 構成に劣後 | **非推奨** |
| **Judge Decoding / DIVERSED / Medusa Typical** | 2024–2026 / ICLR / AISTATS | [arXiv:2501.19309](https://arxiv.org/abs/2501.19309) · [arXiv:2604.07622](https://arxiv.org/abs/2604.07622) · [arXiv:2401.10774](https://arxiv.org/abs/2401.10774) | **`[L0]`–`[L3]`** | **No (Lossy)** | 無劣化パリティ契約に反するため標準禁止。非厳密用途のオプトイン研究枠のみ | **オプトイン** |

### 主要 OSS 実装の参照先（2026 年時点）
- **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm), [vllm-project/speculators](https://github.com/vllm-project/speculators)): `eagle3`, `mtp`, GPU 常駐 `suffix`（Model Runner V2）, `[ngram]` PLD, Qwen3.5 GDN `TreeWY` 議論。
- **SGLang** ([sgl-project/sglang](https://github.com/sgl-project/sglang), [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge)): `--speculative-algorithm EAGLE3` / NextN `MTP` の CUDA Graph 検証、`SpecForge` 分離学習パイプライン。
- **llama.cpp** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)): `--spec-type` (`draft-eagle3`, `draft-mtp`, `draft-dflash`, n-gram)、GDN 投機ロールバック課題（Issue #32776）。
- **ArcticInference** ([snowflakedb/ArcticInference](https://github.com/snowflakedb/ArcticInference)): SuffixDecoding の C++/Python 本番実装。
- **TensorRT-LLM** ([NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)): `mtp.py`, `MTPHiddenStatesManager`, `use_dynamic_tree=True`, `chain_speculative_sampling`。

---

## 7. `IKISUGI-phase0` 段階的実装・検証プロトコル

1. **Wave 1（即効・学習ゼロ・数日以内）`[L0]` / `[L1]`**:
   - **W1-a (`blk.64` Sink+Sliding Window リングバッファ `S=64, W=2048`)**: Unshifted Post-RoPE で `kc_mtp/vc_mtp` を `4.38 MiB` へ圧縮（`1M` VRAM **`+2.121 GiB` 回収**、`mtp1_ms ≈ 1.08 ms` 定数化）。検証ゲート：`8K / 32K / 64K / 128K` 実充填＋Needle コピープロンプトで `mean_tau` 劣化 `< 2%` かつ `64K` で `FoRE 1b` が `41.93 → ~50 tok/s` 級へ回復することを確認。
   - **W1-b (Sampled `T=1.0` RRSw 非復元 2 枝無偏検証)**: `qsa27b_engine.cu:2678,2919,3006-3085` と `sampler.cu` を修正し、`2a-mtp` 非分岐時の `1b` 完全同値化と分岐時の 2 段残差検証を導入。検証ゲート：小語彙全列挙 TV `< 1e-6` ＋ `32K Sampled` で `2a-mtp >= 57.8 tok/s`。
   - **W1-c (V100 `kInitVerMs` 校正 + `len_b <= 1..2` OPT-Tree 剪定 + コンテキスト適応ルーター安全弁)**: `ema_ver_ms` を実測値（Greedy/Sampled・線形/木別）へ更新、`--fore-fork-p1 0.45`・`len_b <= 1` 優先を検証。万一 Dense `blk.64` を選択する場合も `mtp_kv_valid_until` 付き `FoRE ↔ DFly2` ルーターを `pos* = 64K` で有効化。
2. **Wave 2（ゼロ GPU ドラフト融合・1–2 週間）`[L0]` / `[L1]`**:
   - **W2-a (CPU 動的 SAM-Decoding / SuffixDecoding + Graft 接ぎ木)**: `code_think`, `ja_python`, `64K` 長文 RAG / Needle で `0 ms` ドラフトバイパスおよび Branch B 接ぎ木を評価。
   - **W2-b (`m_p1 < 0.50` 限定 `P_mix` 確率混合 & FlashSpec UCB1 バンディット)**: 14 問＋長文コーパスで `Δτ > 0.025` の純増を確認できた場合のみデフォルト有効化。
3. **Wave 3（V100 カーネル基盤強化）`[L2]`**:
   - `k_mtp_flash_decode_part` スケール分離・`int4` コアレス化（Dense 必要時）、`native_quantize_q8_1_il` の `T <= 8` 対応、FlashSpec 型 $O(1)$-SRAM 248K 検証カーネル、および多枝拡張時の **TreeWY** GDN 検証導入。
4. **Wave 4（次期ドラフター再学習）`[L3]`**:
   - `PROPOSAL_DFLY2_PHASE5.md` の `G0` ゲート通過後、**EAGLE-3 多層融合 + Training-Time Test + HASS Top-k 蒸留**（および 1-pass **DFlash** ブロック拡散の PoC）を DFly2 Phase 6/7 へ投入。

# DR 最終監査 & マスター研究・実装プレイブック（Opus 5.5 xhigh 最終裁定版）

- **対象**: `Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf`（48 GDN + 16 QSA v2 sparse-MLA, `blk.64` MTP `Q6_K/Q8_0`, DFly2 p4/p5, FoRE 1a/1b/2a/2a-mtp）× 単機 Tesla V100 32GB (`sm_70`) × 1M (`1,048,576`) コンテキスト
- **監査日**: 2026-12-02 ／ **対象コード**: `IKISUGI-phase0` HEAD `77b4295`（bench は `f16e199`、`feat/fore-mtp-dfly2`）／ `qsa-mla` `main` + `docs/deep-research-20261202` + `design/*`
- **入力**: DR-1〜DR-6（`/tmp/dr_track_{1..6}_neon.md`）、実ソース、bench アーカイブ（`docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/`）、`qsa-mla/docs/FINDINGS.md`、PR #9 提案書（`design/gdn-fp16-sr-state`）
- **READ-ONLY 遵守**: 3 リポジトリへの編集・git 書込はゼロ。`sm_70` のコンパイル検証はセッションの scratchpad 上の使い捨てコピーで実施し、終了後に削除した（再現手順は付録 A）。

### 証拠ラベル凡例
| ラベル | 意味 |
|---|---|
| **[実測]** | bench アーカイブ／FINDINGS の実機計測値 |
| **[コード検証]** | 本監査で該当行を直接読んで確認 |
| **[コンパイル検証]** | 本監査で `nvcc 12.9 -arch=sm_70 -O3` + `ptxas -v` + `cuobjdump -sass` により再現 |
| **[推定]** | 解析・外挿による見積り（実測前の目安） |
| **[W]** | 本監査で Web 上に実在を確認した文献 |
| **[K]** | 2026 年以前から確立済みの既知文献 |
| **[L]** | プロジェクト台帳 `SOURCES.md` S30–S69 由来（台帳自体が AI 編纂のため独立検証は未了） |
| **[要再検証引用]** | 実在または主張内容を確認できなかった引用 |

---

## エグゼクティブ・サマリー

### A. 計画全体を書き換える 4 つの横断的事実（6 トラックすべてに影響）

1. **「1M 空き VRAM 3.23 / 5.72 GiB」は DFly2 ロード前の値で、実際の余力はもっと小さい**［コード検証：`qsa27b_engine.cu:1024` の `engine ready` 出力は `init()` 内にあり、`dfly2.load()` が呼ばれるのは後の `:3547`］。DFly2-Q8 は **1.39 GiB**［実測：`smoke_1m_b4.txt`］なので、ロード後の実効空きは次のとおりです。
   - FoRE 構成（MTP + DFly2-Q8）: **≈1.84 GiB**
   - DFly2 単体構成: **≈4.33 GiB**

   DR-6 だけがこれに気づいていました。DR-1・DR-5 は 3.23/5.72 GiB を、DR-2・DR-3 は旧スモークの 3.63 GiB を基準に VRAM 収支を組んでいるため、FoRE 側の残余見積りはすべて **約 1.4 GiB 過大**です。
2. **1M を「充填」したデコードは一度も計測されていない**［実測の出典確認］。「1M Plain 38.83 tok/s」「1M FoRE 1b 61.22 tok/s」は、どちらもプロンプトが 64〜169 トークンで 1M を確保しただけの値です。1M 充填時の Indexer 走査、`k_qsa_v2_select_topk`、dense な `blk.64` 走査（線形外挿で `mtp1≈45.7 ms`）の実コストは未知です。したがって **Wave 0 の最初の作業は 256K/512K/1M 充填プロファイル**になります。
3. **64K 充填の結果は `n_gen=32`（14 ラウンド程度）しかなく、τ の統計誤差が大きい**［実測］。「64K で DFly2 が逆転」という方向性は堅いものの、クロスオーバー位置（`pos*≈64K`）の精度は低いと見るべきです。
4. **層を選ぶ根拠として使われた Swap-Back（F16-5）は量子化感度ではない**［コード/文書検証：`FINDINGS.md:221` は「教師 K・教師 V（`k_proj+k_norm+RoPE / v_proj`）+ 生徒 Q」への差し戻し、つまり MLA 近似誤差の全体］。DR-1（L27/47/35/43）と DR-6（L27/35/47/63）はどちらも、これを `c_kv` の Q8 化対象を選ぶ根拠に誤用しています。

### B. 3 層構造で見た結論

| 区分 | 何が効くか（裁定済み） | 代表的な効果 |
|---|---|---|
| **追加学習なしで即効 `[L0]/[L1]`** | ① FoRE 2a/2a-mtp の Sampled 検証欠陥修正（1b 相当の経路 + RRSw）② YaRN の qsa27b 全 RoPE サイト接続（ctx>256K のとき静的に有効化、DFly2/MTP/Indexer も同期）③ GDN 状態の Full FP32 化（PR #9 を置き換え）④ `blk.64` の Sink+Window リング（StateCheckpoint にリングを含める）⑤ Indexer の Sink/直近ピン留め（加算型）⑥ `c_kv` IQ4_NL LUT（fake-quant で先に検証）⑦ 層別 Q8 感度スキャン → 選択 Q8 ⑧ V100 専用の mmvq テーブル ⑨ verify コストモデルを木/線形・Greedy/Sampled で分離 | 32K Sampled 2a-mtp `53.15→≈57.8 tok/s`［推定、1b と同値化］／1M 確保で `+2.12 GiB` を回収し `mtp1` を約 1.1 ms で定数化［推定］／>256K の RoPE が分布外になる状態を解消 |
| **エンジン大改修 `[L2]`** | `idx_scores` のストリーミング Top-K + スクラッチアリーナ、`idx_pooled` Row-INT8、`select_topk` の多 CTA 化（**先に 1M 充填で計測**）、**Hybrid MLA+GQA（教師 GQA を学習なしで差し戻す）**、MLA デコードの 2 CTA/SM（`launch_bounds(256,2)` + SMEM エイリアシング + K-tiling）、`m8n8k4` による W4A16 verify GEMM、盲目層の Dense フォールバック | 1M の VRAM を `+1.1〜1.6 GiB` 回収［推定］、verify `T=6..8` の短縮余地 1.2〜1.5×［推定］、1 GiB あたり精度回復量が `c_kv` Q8 比で **約 10×**（Hybrid GQA） |
| **モデル大改修 `[L3]`** | 128K–512K プレフィックスキャッシュを使った Indexer + MLA の Tail-FT（DSA Stage 1+2）、Output-Aware SVD + 4 層ピンポイント `r=512`、Opal On-Policy 自己蒸留、DFly2 Phase 6（EAGLE-3 特徴融合 + SpecOPD） | 128K 構造化検索 `−5.0 pt` の根治、Macro KL `<0.025`、ドラフト τ の向上 |

### C. 5 大裁定の結論（詳細は Section 1）

1. **`c_kv` Q4→Q8**: 一様 16 層 Q8（`+3.00 GiB`）は、FoRE 構成では VRAM 不足のため**却下**（OOM）。順序は「IQ4_NL（+0 GiB）→ 層別 Q8 **感度**スキャン → 1〜2 層だけ選択 Q8」。余剰 VRAM は Q8 より **Hybrid GQA 差し戻し（L35/L27/L47）** に投資する方が 1 GiB あたり約 10× 有利です。
2. **GDN 状態**: **PR #9（FP16+SR）を Full FP32 デフォルトで置き換える**。PR #9 は「v3: FP32 をデフォルトとし、FP16(SR) は任意のコンパクトモード」へ改訂します。
3. **RoPE / NaN 群**: 真の P0 は「YaRN 未接続」（>256K 精度の前提条件）だけです。FP32 RoPE の位相ドリフト、`k_mla_kv_write` の NaN、`sparse_flash` の `m_old` は**誤報または実用上到達不能**。Sink/直近ピン留めの欠如は**真の設計欠陥（P1）**です。
4. **`blk.64` / 投機**: 2a-mtp Sampled の劣化メカニズムは**コード行レベルで実証済み**。リングは無損失で有効ですが、`--serve RESUME` で使うには**リング自体のスナップショットが必須**（新規指摘）。`kInitVerMs` が「2 倍過小評価」という主張は**誇張**で、真の問題は木/Sampled のコスト段差を単一テーブルに混ぜていることです。`k_mtp_flash_decode_part` の遅さの原因は**ロード整列ではなく、SHFL と冗長な softmax（SFU 律速）**です。
5. **`sm_70` システム**: `m8n8k4` が `HMMA.884` になることは**コンパイルで確認**。SMEM エイリアシングの解析は正しいものの、**レジスタ 147〜152 本で 1 CTA/SM に縛られる**点が DR-5 では抜けています（`launch_bounds(256,2)` で 128 本・スピル 0 は確認済み）。`select_topk` が 10× 速くなるという主張は**未計測**。PCIe オフロードの却下は**支持**します。

---

## Section 1: 5 大クロス・トラック裁定 & 実コード P0 バグ監査

### 1.0 横断メタ訂正：真の 1M VRAM 台帳（すべての裁定の前提）

| 構成（ctx=1M, chunk=512, B4 KV 7.875 GiB） | ログ表示の空き | 後からロードされる DFly2 | **真の実効空き** | 根拠 |
|---|---:|---:|---:|---|
| DFly2-Q8 単体（MTP なし） | 5.72 GiB | −1.39 GiB | **≈4.33 GiB** | `engine.cu:1024` の出力 → `:3547` で load［コード検証］、`smoke_1m_b4.txt`「1.39 GiB Q8_0」［実測］ |
| FoRE（MTP `blk.64` 重み 0.33 + MTP KV Q8/Q8 2.125 + scratch 0.04 + DFly2-Q8） | 3.23 GiB | −1.39 GiB | **≈1.84 GiB** | 同上（DR-6 の 1.81 GiB とほぼ一致） |
| FoRE + DFly2-Q4_K（0.74 GiB） | — | — | ≈2.49 GiB［推定］ | DR-6 §2.1 |

> **必須の計測修正（P0-0）**: `dfly2.load()` の後と、最初の CUDA Graph キャプチャの後にも `cudaMemGetInfo` を出力する。cuBLAS workspace やグラフ実体化による追加確保も含めて把握すること。

**この訂正によって無効になる主張**
- DR-1:「全 16 層 Q8 で FoRE 残 +0.23 GiB」→ 実際は **−1.16 GiB（OOM）**。「4 層 Q8 で FoRE 残 2.48 GiB」→ 実際は ≈1.09 GiB。
- DR-5:「3.23 → 6.88 GiB」→ FoRE 構成の実際は **1.84 → ≈5.0〜5.6 GiB**（Wave 2 で回収した後）。
- DR-2/DR-3:「空き 3.63 GiB」は Phase 0 の `Gemm::init` 回収前の旧スモークの値。

---

### 1.1 裁定 1: `c_kv Q4_0 → Q8_0` の ROI（DR-1 / DR-5 vs DR-6）

**一次証拠**（`FINDINGS.md:362-370`, F16-5）［実測］

| 指標（封印 `test100`） | B4 `q4_0/q8_0` | B4 `q8_0/q8_0` | 差（= 一様 Q8 化の上限） |
|---|---:|---:|---:|
| Macro KL | 0.02761 | 0.02665 | **−0.00096 nat**（残差の 3.5%） |
| Macro Top-1 | 92.80% | 93.20% | +0.40 pt |
| `recall` KL / Top-1 | 0.0365 / 87.36% | 0.0352 / 89.04% | −0.0013 / **+1.68 pt** |

**1 GiB あたりの効率比較**（swap-back の値は dev50 ベースで、層を足し合わせても加算にはならない）

| 投資先 | 1M ΔVRAM | 期待回復（KL） | nat/GiB | 学習 | 判定 |
|---|---:|---:|---:|---|---|
| 一様 16 層 `c_kv` Q8 | +3.00 GiB | −0.00096（test100 実測の上限） | **0.00032** | 不要 | FoRE 構成では OOM、DFly2 単体でも最低効率 |
| 4 層 Q8（DR-1: L27/47/35/43） | +0.75 GiB | **不明**（根拠が誤用） | 不明 | 不要 | 感度スキャン前は不可 |
| IQ4_NL / Lloyd-Max LUT（全 16 層） | **±0** | Q4 誤差の 20〜45% 程度［推定］ | ∞ | 不要 | **第一手** |
| **教師 GQA 差し戻し L35**（Hybrid, Q4/Q4 KV） | +0.5625 GiB | +0.00226（swap-back） | **≈0.0040** | **不要**（B4 重みのまま測定済み） | **最良**（エンジン側は `[L2]`） |
| 同 L27（r256 → GQA） | +0.703 GiB | +0.00251 | ≈0.0036 | 不要 | 同上 |
| 同 L47（r384 → GQA） | +0.633 GiB | +0.00243 | ≈0.0038 | 不要 | 同上 |

**裁定**
1. **DR-1 と DR-6 の層選定はどちらも根拠を誤用している**。F16-5 の swap-back は「MLA 経路全体を教師の GQA に戻した」ときの回復量で、Q4→Q8 の感度ではない（`FINDINGS.md:221`）。層ごとの量子化感度データは B4 には存在しない（Phase 1 の Step-0 `q4/q8` 層出力 MSE は旧構成のみ）。
2. **実行順序（確定）**
   1. **IQ4_NL / ガウス Lloyd-Max 16 値 LUT を fake-quant で A/B**（dev100 → test100）。`kQsaIq4nlTable` は `qsa27b_hmma.cuh:23-25` に既存［コード検証］。書込 2 カーネル（`k_mla_kv_write`/`_tree`）と読込 6 カーネル、さらに **同じカーネルを使う DFly2 読込経路**（`engine.cu:2150` は全体フラグを DFly2 へ渡している［コード検証］）を**同時に**変更すること。DFly2 だけ取り残すと無損失性は保たれるが τ が崩壊する。
   2. **層別の Q4→Q8 感度スキャン**: 1 層だけ Q8 にした fake-quant を 16 回 dev100 で回し、ΔKL と Δrecall Top-1 を測る。
   3. 測定で上位への集中が確認できた 1〜2 層だけ選択 Q8 にする（r256 は +0.125、r384 は +0.1875、r512 は +0.25 GiB/層）。`bool mla_kv_q8`（`engine.cu:695`）を層別配列にする際は、DFly2 のペア層 L51/55/59（qi 12〜14）も層別フラグで読むよう修正が必要。
   4. **一様 Q8**: FoRE 構成では Wave 2 の VRAM 回収が終わるまで**却下**。DFly2 単体構成では入る（残 ≈1.33 GiB）ものの、1 GiB あたりの効率は最低なので、**余剰 VRAM は先に Hybrid GQA 差し戻しへ回す**。
3. DR-5 の「`c_kv` Q8 を最優先 PASS」は VRAM 基準の誤りと効率比較の欠落から**棄却**。DR-6 の「一様 Q8 は低 ROI」は**支持**。

---

### 1.2 裁定 2: GDN Full FP32（+72 MiB）vs PR #9 FP16+SR（DR-2 vs PR #9 / DR-6）

**コード事実**［コード検証］
- HEAD の `k_gdn_seq`（`qsa27b_kernels.cuh:323-390`, `__launch_bounds__(512)`）は**毎トークン BF16 RTN**（`:357`, `:366`）。末尾 `:389` で BF16 ストア。**DR-6 の「Phase 0 で GDN FP16+SR 基盤を実装済み」は誤り**で、PR #9 は未実装。
- `qsa_f32_to_bf16`（`:318-322`）: `0x7FFFFFFF`（CUDA の正規 NaN）が `0x8000`（−0.0）に化けることを手計算で確認。NaN を黙って消す既存バグで、真だが影響は小さい（FP32 化で自然に消える）。
- FoRE の木/コミット用カーネル `k_gdn_tree_verify`（`:430`）と `k_gdn_seq_indexed`（`:555`）は PR #9 の「6 箇所」リストから漏れている（DR-2 の指摘は正しい）。
- `fore_round` の `wait_async_gdn()`（`engine.cu:2588`）は `cudaStreamWaitEvent` による **GPU 側の依存**で、ホストをブロックはしない。`st_gdn` 上のコミット（`:2454-2463`）が触るのは `conv[i]`・`S[i]` と、verify 保存バッファ（`v_qkv/v_hc/v_alpha/v_beta`）の読み出しだけ。`:1769` のコメントには「DFly2 ドラフトの裏でオーバーラップさせる」という本来の意図が書かれている。したがって wait を verify 直前まで遅らせる案は、**MTP/DFly2 が使うバッファとのエイリアシング監査を条件に**妥当。

**`sm_70` コンパイル再現**［コンパイル検証、付録 A］（`k_gdn_seq` の 4 変種を単体化して比較）

| 変種 | Regs | Stack / Spill | 実 SASS 命令数 | `BRA` | `F2F` |
|---|---:|---|---:|---:|---:|
| HEAD BF16-RTN | 64 | 0 / 0 | 1,096 | 24 | 0 |
| **Full FP32** | 74 | **0 / 0** | **688** | 24 | 0 |
| FP16-RN | 90 | 0 / 0 | 872 | 24 | 96 |
| **PR #9 v2 FP16-SR**（仕様どおり移植） | 64 | **16 B / 12 B st + 12 B ld** | **4,096** | **472** | 32 |

**DR-2 の主張の正誤**
- ✅ **正しい**: SR 版は 3.7× の命令膨張、`BRA` 472、小さなスピル。FP32 版が最短・最もクリーン。
- ❌「`__launch_bounds__(512)` で Volta の上限が 64 reg」は**誤り**。実際の上限は 65536/512 = **128**（同じ bounds の `k_gdn_tree_verify` は 88 reg［コンパイル検証］）。ptxas が自分で 64 を選んでいるだけなので、スピルは `maxrregcount` か分岐の少ない SR 実装で解消できる。
- ❌ SASS 命令数は cuobjdump の行数（1 命令 2 行）を数えたもので、**2 倍に計上**されている（比率は正しい）。「~132 KiB で L1 I-cache を超える」も誤りで、実サイズは **≈64 KiB**（Volta の L1i 128 KiB 未満）。スピル箇所はプロローグ（`0x07d0`）と末尾付近（`0xf390-0xf770`）で、ホットな SR 展開の本体ではない。
- ✅ 乱歩誤差の式 `RelRMSE_SR ≈ 2^-10/√(6(1−g²))`（g=0.9999 で 2.8%）は導出として正しい。ただし DR-2 自身の表 2-1 でも、雑音入力が強い条件では FP16-RN の方が SR より RMSE が小さい。SR の利点は、凍結や書込消去が起きる領域（表 2-2）に限られる。
- 一次文献 *Lost in Rounding*［W: arXiv:2611.12127］は「**同じ幅の bf16 SR** で、長さ膨張が 5 モデル中 4 モデルで消えた」と報告している。つまり観測された病理には SR でも十分効く。

**コスト**［推定］
- GPU の VRAM は `+72 MiB`（真の FoRE 空き 1.84 GiB の 3.9%）。
- デコード T=1 で `+144 MiB/tok` の R+W → `+0.2〜0.3 ms/tok`（HV=48 CTA が 80 SM 中 60% しか使わないため帯域が下がることも考慮）。
- FoRE の 1 ラウンドあたり（tree_verify の読み + 索引コミットの R+W）は `+0.3 ms`（約 0.7%）。
- ホストのスナップショットは 77.66 → 149.66 MiB/snap（`kMaxSnaps=8` で 621 MiB → 1.17 GiB）。`state_blob_bytes()` は `*2` 固定（`engine.cu:1815`）。

**最終裁定: PR #9 を置き換え（Supersede）、v3 として次の内容に改訂する**
- **デフォルトは Full FP32 状態**。理由は 4 つ。① PR #9 の P0-1（`abs_pos` と `d_pos` の競合契約）が構造的に不要になる。② ソルトに依存する非決定性がなくなる。③ seq 経路が WY の FP32 チャンク内累積と整合し、`split_pre` や `--chunk` の違いによる分岐要因を除ける。④ 参照実装（FLA 系の FP32 状態）と一致する。
- PR #9 から**残すもの**: NaN を保持する飽和変換（ホストスナップショットを FP16 に圧縮する場合に使う）、`|S| ≤ max|v|/√(1−g²)` の上界証明、Gate 1〜4（FP32 を参照系にした比較）。FP16+SR は「マルチセッション、または VRAM が逼迫したとき用の任意モード」として温存する。
- **変更点**: 4 カーネル（`k_gdn_seq` / `k_gdn_tree_verify` / `k_gdn_seq_indexed` / `k_gdn_wy_recur` のロード/ストア）、`state_blob_bytes`/`save`/`restore`、`reset()` の memset、`StateCheckpoint` への形式タグ追加。WY 内の `__float2half`（`:699-702, 748, 795, 838`）は**理論上のみのハザード**なので、P2 の防御的な飽和クランプにとどめる。

---

### 1.3 裁定 3: 1M RoPE・YaRN 未接続・Sink/直近ピン・NaN ハザード（DR-1 & DR-3）

| # | 主張（出典） | 判定 | 証拠 |
|---|---|---|---|
| a | FP32 RoPE の位相ドリフト（1M で 1.43°〜7.16°）は P0 バグ（DR-1） | **誤報（P3 以下）** | `strata_qsa27b` は `--use_fast_math` なしでビルドされる（`cmake/strata_gpu_engine.cmake:597` と、fast_math を付ける `:248-261` の対象リストは `native_*.cu` だけ）［コード検証］ので、`sincosf` は正確に範囲縮約される。`p=0` は `inv_freq=1` で `theta=pos` が厳密（2^24 未満）。`p≥1` の誤差（約 1e-2 rad）は、参照実装（HF/vLLM の FP32 角度計算）と同じ条件。FP64 化はむしろ参照から外れる |
| b | `rope_scaling.hpp` の YaRN が qsa27b に未接続（DR-3） | **真・P0**（>256K 精度の前提条件） | `grep` の結果、`src/qsa27b/` に include は 0 件（使っているのは `rope.hpp`・`mtp.cpp` など別エンジン）［コード検証］。補正帯域 `p=14..22`、`mscale=1+0.1·ln4=1.1386`、波長 `p=22/23/24 → 408K/675K/1.12M` は再計算で一致 |
| c | DFly2 の `rope_base=1e7f` がハードコード（DR-1） | **潜在 → YaRN 接続と同時に P0** | `dfly2_drafter.cuh:176`。モデル側は `engine.cu:298` で GGUF の値（現状 1e7 で一致）。YaRN を入れたときに DFly2 の q とターゲットの `k_rope` がずれると、無損失のまま τ が崩壊する |
| d | Sink・直近窓のピン留めがなく、`0.0f` の同点は古い順に採用（DR-3） | **真・P1（設計欠陥）** | `k_qsa_v2_select_topk`（`:1205-1429`）は大域 Top-K だけで、同点（`ord==thresh`）は idx 昇順に採用［コード検証］。`pos%4==0` のとき `pos-1` すら保証されない（下流の `tail_start` 計算は `:3836-3842`） |
| e | `k_mla_kv_write` の非飽和 `__float2half` → `(8−8)·Inf=NaN`（DR-1） | **実用上は到達不能（P3 の防御策）** | Q4_0 は `|mx|/8 ≥ 65520`、つまり `|c| ≥ 5.24e5` が必要。Q8_0 は `amx ≥ 8.32e6` が必要（`:2996, 3016, 3073, 3085`）。上流がすでに壊れていない限り起きない |
| f | `k_qsa_mla_sparse_flash_wmma:3712` に `m_old` ガードがない（DR-1） | **誤報** | `sh_m` の初期値は有限の `−1e30f`（`:3548`）なので、`__expf(−1e30−x)=0`。NaN は発生しない |
| g | WY 内の非飽和 `__float2half`（DR-2） | **理論上のみ（P2）** | PR #9 の上界により、`|v|≲900` なら `|S|<65504`。飽和クランプは数命令で済む |

**YaRN 接続の実装方針（裁定）**
1. **静的 YaRN は `ctx > 262,144` のときだけ有効にする**。低周波の補間は短い文脈の挙動も変えるため、256K 以下は現状と同じ数値のまま保つ。
2. 13 箇所の RoPE サイト（MLA の `q_prep`/`kv_write` とその `_tree` 版、Indexer の `k_pool`/`q_prep`（`_dyn`/tree 含む）、GQA、`blk.64` MTP の `attn_prep`、DFly2 の 3 サイト群）を**1 コミットで同時に**切り替える。
3. **`mscale` の適用位置**: 参照実装は `rope_scaling.hpp::rope_scaled_angle` と同じく `cos/sin × mscale` を回転次元にだけ掛ける。DR-1 の「全次元の softmax scale に掛けるべき」は参照と食い違うため、A/B の候補扱いとする。Exact KNorm の `inv_rms` は回転前の生 `kr` から計算されるので（`:3036-3046`）、`cos/sin` に mscale を畳み込んでも相殺されない。
4. 推論時だけの位置再インデックス（RiRoPE 系）は禁止という DR-3 の結論自体は妥当。ただし根拠の引用（`2611.37952`, −21.24 pt）は **[要再検証引用]**。

**ピン留めの実装方針（裁定）**: DR-3 の置換型（大域 476 + ピン 36）ではなく、**加算型（大域 512 + Sink 4 + 直近 32 = 548 ブロック）を推奨**する。大域の予算を削らないためで、`top_blocks`/`snap_top_blocks`/`ver_top_blocks` のストライドを 548 に拡張する。大域選択は `[N_sink, n_completed−N_recent)` の互いに素な区間から行い、下流が重複排除しないことによる二重計上を防ぐ。疎 MLA の読込は +7%。DFly2 の snap にも Sink と直近窓が伝播するので、τ を再計測すること。

---

### 1.4 裁定 4: `blk.64` リング・MTP カーネル・RRSw・`kInitVerMs`（DR-4 vs DR-5 vs DR-6）

**(i) 64K 充填で DFly2 p5 が FoRE に勝った理由**（`runs_longctx.csv`、`n_gen=32`）［実測］

| 構成 | bb | mtp1 | corr | head | verify | commit | **round 合計** | τ | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DFly2 p5 | 3.30 | — | 1.27 | 0.58 | 41.58 | 0.17 | **46.90** | 2.385 | **50.73** |
| FoRE 1b (p5) | 3.14 | 3.78 | 0.95 | 1.73 | 42.38 | 0.74 | 52.72 | 2.357 | 41.93 |
| FoRE 2a-mtp (p5) | 3.16 | 3.90 | 0.96 | 1.76 | 43.97 | 0.65 | 54.40 | 2.538 | 43.77 |

- 2a-mtp の 1 ラウンドは DFly2 より **+7.5 ms（+16%）**。内訳は dense な `mtp1` +3.90、248K `lm_head` +1.18、verify +2.39（T が大きく木 verify）、commit +0.48。対する τ の増分は +6.4% しかない。
- **敵対的な補足**: 64K では FoRE 1b の τ（2.357）が DFly2（2.385）を**下回っている**。リングで `mtp1` を約 1.1 ms にしても、1b の 1 ラウンドは約 50.0 ms で DFly2 の 46.9 ms に届かない［推定］。DR-4 の「リング化で ~50 tok/s、DFly2 と同等」は τ=2.50 という楽観的な仮定に依存している。したがってリングは「VRAM 回収と 1M 充填時の破綻回避」が主な価値で、**勝者の切替（ルーター）は引き続き必要**。

**(ii) 32K Sampled（T=1.0）で 2a-mtp（53.15）が 1b（57.83）に負けた理由 — DR-4 の診断を実証**［コード検証］
- 1b は `mtp_step1(pos0, false, do_sp, sampled, d_spec_qrows, …)`（`engine.cu:2620`）で `c1 ~ Q_mtp` を引き、最大結合受理率 `1−TV(P,Q_mtp)` を得る。
- 2a-mtp は `mtp_step1(pos0, true, false, false, nullptr, …)`（`:2678`）で、Sampled でも決定的な top-1/top-2 を使う。さらに `use_tree_ver = … || (fore_mode==3 && sampled && len_a>0)`（`:2919`）により、**分岐していないラウンドも含めて**全ラウンドが Appendix A.5 の 2 段検証（`:3006` 以降：`y0 ~ P` を独立に引いて `cand_a[1]` と一致判定）に落ちる。ルートの受理率は `P(m_tok1)` まで下がる。
- **出力分布は厳密なまま（無損失）だが、効率が欠陥**。真の P0（性能）。
- **最小修正（L0, 約 10 行）**: Sampled かつ分岐しない場合は 1b と同じ経路（Q_mtp からサンプルして線形 spec verify）にする。**分岐時**は RRSw（非復元の逐次棄却）にする。分岐判定は実現値 `X_A` に依存させず、`Q_1` の統計量だけで行うこと（無偏性の条件）。原典は **RSD**（Jeon+ 2024［W: arXiv:2402.14160］）で、DR-4 が付けた `2401.06706` は MCSD への誤帰属。

**(iii) `k_mtp_flash_decode_part`（`:2464-2560`）の帯域 5.68% — 数値は正しいが原因の特定は誤り**［コード検証 + コンパイル検証］
- 1 トークンの K/V 読込は warp ごとに連続 32 B で、**コアレスされている**。DR-4 の言う「34 B 非整列の 1 byte スカラロード」が律速ではない。
- 本当の律速は 2 つ。
  - トークンごとに、全 8 warp が HD 方向に分割した内積を **6 ヘッド × 5 段の `__shfl_xor` で縮約**している（warp あたり 30 SHFL/トークン）。
  - その後、**256 スレッド全員が同じ online softmax を冗長に実行**する（ヘッドあたり `expf` 2 回、つまりトークンあたり 12 回/スレッド）。
- その結果 SHFL と SFU が律速になる。61〜63 reg・スピル 0［コンパイル検証］で、原因はレジスタではない。
- **改修の方向**: warp ごとに別のトークンを担当させ、レーンごとに 8 次元をベクトルロード → warp 内で縮約 → softmax は warp 単位で 1 回だけ。リングを採用すれば走査は 2,112 トークンで一定になるので、優先度は P2 に下がる。

**(iv) `kInitVerMs` の「2 倍超過小評価」— 誇張**［コード検証 + 実測］
- 初期値は `{26.0, 29.5, 32.0, 34.5, 36.5, 38.5, 41.0, 43.5}`（`engine.cu:658`）。オンライン EMA（`α=0.2`、`:2229/2358/3145`）で補正される。
- **線形 Greedy の実測**は 32K p5 で DFly2 が T≈2.78 のとき 32.72 ms、1b が T≈3.18 のとき 33.96 ms。初期値（32.0〜34.5）とは ±2 ms 以内で整合し、傾きは約 3.1〜3.5 ms/T（仮定は 2.5）。
- DR-4 の回帰（17.51 + 5.36T）は木/線形と Greedy/Sampled の混在を拾っている。T=6 での予測 49.7 ms は、実測の verify(T=6) 36〜42 ms と矛盾する。
- **真の問題**: 木 verify（+3〜4 ms：`k_gdn_tree_verify` が 96 CTA で 2 wave になる）と Sampled（+4 ms）の段差を、T だけを添字にした単一の EMA に混ぜていること。対策は **`ema_ver_ms[lin|tree][greedy|sampled][T]` への分離（L1）**。
- 付随する安価な改修: `k_gdn_tree_verify` を `__launch_bounds__(512,2)` にすると 64 reg（スピル st 28 B / ld 32 B）で 2 CTA/SM になり、96 CTA が **1 wave** に収まる［コンパイル検証］。実効は要計測。

**(v) `--serve RESUME` での安全性**［コード検証］
- `state_blob_bytes()`/`save_state_blob()`（`engine.cu:1814-1838`）が保存するのは GDN `S`・`conv`・`idx_k_pre` の末尾・`d_last_h` だけで、**`kc_mtp`/`vc_mtp` は保存しない**。RESUME（`:3693-3697`）は `reuse−1` の 1 トークン分だけ `mtp_kv_only` を実行し、`kc_mtp[0..reuse-2]` は物理的に残っていると暗黙に仮定している。
- **ルーター（dense のまま `mtp_kv_only` を省略する案）**: KV に穴が空いてサイレントに壊れる。チェックポイントに `mtp_kv_valid_until` を追加し、超えた場合は DFly2 に固定する（DR-4 に同意）。
- **リング（新規指摘）**: RESUME 後、ライブセッションが `reuse` より先まで進んでいると、`reuse` 付近に対応するリングのスロットは後続の位置で**上書き済み**になる。ウォーム直しには過去位置の隠れ状態が必要だが、それは保存されていないため不可能。したがって **リング本体（Sink 64 + Window 2,048、Q8/Q8 で 4.38 MiB/snap）を `StateCheckpoint` に含めることが必須**（ホスト側は 8 スナップで +35 MiB）。リングは常に書き込まれるので、ルーター由来の KV 穴の問題はなくなる。
- RRSw は永続状態に触れず、サンプラーの乱数種も `(seed, pos)` で決まる（`to_kernel_sampler(*sp, seed, pos0)`）ため、RESUME と両立する。

**(vi) リングの定量（裁定値）**
- VRAM は **−2.12 GiB**（2,176 MiB → 4.38 MiB）［算術検証］。
- `mtp1` は ≈1.0〜1.1 ms で一定（p=169 時の実測 1.00 ms を基準にした線形モデル）［推定］。DR-6 の「<0.8 ms」は固定費（約 0.99 ms）と矛盾するので誤り。
- **無損失**（ターゲット verify は変わらない）。τ のリスクは長距離コピーで、SAM/Suffix で補完する。

---

### 1.5 裁定 5: `sm_70` の PTX・FlashMLA SMEM・TopK・PCIe（DR-5）

| 主張 | 判定 | 証拠 |
|---|---|---|
| `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` は sm_70 でネイティブに動く | **真** | CUDA 12.9 で `HMMA.884.F32.F32.STEP0..3` の 4 命令に下ろされる［コンパイル検証］。CUTLASS の `SM70_8x8x4_F32F16F16F32_NT` と QuadPair の構成も一致 |
| `mla_flash_wmma_smem_bytes<R> = 112R + 36,288`（R=512 で 93,632 B） | **真** | `:3783-3793` から再計算 |
| `sh_s0+sh_s1`（9,216 B）を `sh_kr` の後半にエイリアス可能 | **真（順序は安全）** | rope QKᵀ のブロックで `__syncthreads()` の後に `sh_s_rope`（前半 9,216 B）へストアし（`:4012-4026`）、その後 nope の MMA が s0/s1 へ書く。次タイルの再ロードは softmax の後の sync より後 |
| エイリアシング + `K_TILE=128` で 41.4 KiB になり **2 CTA/SM** | **条件付き（DR-5 は条件を見落とし）** | 現状 **147〜152 reg × 256 thr** なので、**レジスタファイルだけで 1 CTA/SM に縛られる**［コンパイル検証］。`__launch_bounds__(256,2)` にすると **128 reg・スピル 0**（R=384/512 で確認）なので両立は可能。ただし R=256/384 もエイリアシングだけでは 55.7/70.1 KB > 48 KB で、K-tiling が必要 |
| `kMlaDecSplits=32` で T=1 のとき 60% の SM が遊休 | **真** | `dim3(kMlaDecSplits, T)`（`:4275`）。ただし T=1 で有効なタイル数は最大 65（2,048+4 トークン ÷ 32）なので、DR-5 の「80 split」は過剰。≤65 が上限 |
| `k_qsa_v2_select_topk` の 1M 充填コストは約 5.3 ms/step で 10× 短縮できる | **構造は真、数値は未計測** | `<<<T, 512>>>` で、3 パスの基数ヒストグラム（11/11/10 bit）+ 出力パス（`:1205-1429`、`engine.cu:1451`）［コード検証］。38 reg、SMEM 8,352 B。1M 充填の計測が存在しないので、**P0 は計測、改修はその後** |
| `native_mmvq.cu:3771` の sm_70 は sm_80（CMP 170HX）のテーブルを流用 | **真** | `{70, kIlRows58_80, …}`［コード検証］ |
| PCIe 3.0 オフロードは ctx≤1M で却下 | **支持** | 層 L の `top_blocks` は `h_L` が確定するまで決まらないという因果の壁、512 個に分散した DMA、HBM に収まること、の 3 点の論証は妥当 |
| `cuMemCreate` は sm_70 でも使える | **使える（注意点あり）** | Linux + CUDA 10.2 以降の VMM（Pascal 以降）。注意点は 2 MiB の粒度、`cuMemSetAccess` が必須、**CUDA Graph はキャプチャ時の VA を参照するので VA を固定して予約する設計が前提**、そして **1M を確保した時点の総量は減らない**（<1M 運用時の弾力性向上にしかならない） |
| Conditional Graph Nodes は CC≥7.0 でネイティブ | **未確認** | IF/WHILE は CUDA 12.3〜12.4、SWITCH と IF-ELSE は 12.8 で導入（バージョン要件は確認できたが、CC 要件は確認できず）。**CUDA 13 は sm_70 を廃止**しているので（`cmake/backends/cuda.cmake` の注記）、ツールチェーンは 12.x（≤12.9）に固定。DR-4 冒頭の「CUDA 13.0」は誤記 |
| `IQ4_XS` に `lop3` のアフィン展開は使えない | **真** | 非線形 LUT のため。FLUTE 型の SHFL LUT にするか、`Q4_K` に統一する（`[L3]` の再量子化） |

---

### 1.6 実コード P0/P1 バグ監査一覧（確定版）

| ID | 内容 | 箇所 | 判定 | 区分 | 修正 |
|---|---|---|---|---|---|
| **P0-0** | 空き VRAM の表示が DFly2 ロード前で、全トラックの VRAM 計画を誤導 | `engine.cu:1024` / `:3547` | **真** | 計測 | load 後とグラフキャプチャ後にも出力 |
| **P0-1** | FoRE 2a-mtp の Sampled 経路で、非分岐ラウンドまで決定的ドラフト + 独立 `y0` 照合になる | `engine.cu:2678, 2919, 2980-3086` | **真**（性能、無損失） | L0 | 非分岐は 1b 経路、分岐は RRSw |
| **P0-2** | FoRE 2a の Branch A が `Q_dfly2` からの確率抽出と独立 `y0` の衝突照合（a_hits 1/27） | 同上 + `:2817/2854` | **真**（性能） | L0 | RRSw（同上） |
| **P0-3** | YaRN が qsa27b に未接続（>256K の RoPE が分布外） | 13 RoPE サイト、`rope_scaling.hpp` 未 include | **真**（1M 精度） | L0 | ctx>256K で静的 YaRN、全サイト同時 |
| **P0-4** | DFly2 の `rope_base` 直書き | `dfly2_drafter.cuh:176` | 潜在 → P0-3 と同時に P0 | L0 | `model.rope_base` と YaRN 引数を伝播 |
| **P0-5** | 1M 充填の計測が存在しない | bench アーカイブ | **真**（計画上） | 計測 | 256K/512K/1M 充填プロファイル |
| P1-1 | Indexer に Sink/直近ピンがなく、同点は古い順 | `kernels.cuh:1205-1429, 1582-` | 真 | L0 | 加算型ピン |
| P1-2 | `blk.64` の dense KV（1M 確保 2.125 GiB、1M 充填で `mtp1≈45 ms`） | `engine.cu:930-931`、`kernels.cuh:2464-` | 真 | L0/L2 | リング + チェックポイント包含 |
| P1-3 | verify コストモデルで木/Sampled の段差が混在 | `engine.cu:658, 2021-2038, 3145` | 真（DR-4 の 2× は誇張） | L1 | テーブル分離 |
| P1-4 | `k_gdn_tree_verify` が 96 CTA で 2 wave | `engine.cu:1288`、`kernels.cuh:430` | 真 | L0 | `launch_bounds(512,2)`（実効は計測で確認） |
| P1-5 | sm_70 の mmvq テーブルが sm_80 の流用 | `native_mmvq.cu:3771` | 真 | L1 | `mmvq_il_parity` で実測生成 |
| P2-1 | `qsa_f32_to_bf16` が NaN を −0.0 にする | `kernels.cuh:318-322` | 真（影響小） | L0 | FP32 化で消える |
| P2-2 | WY 内の非飽和 `__float2half` | `kernels.cuh:699-702, 748, 795, 838` | 理論上のみ | L0 | 飽和クランプ |
| P3-1 | `k_mla_kv_write` のスケールが Inf になる | `:2996, 3016, 3073, 3085, 3125, 3144` | 到達不能 | L0 | 任意（防御） |
| ✗ | FP32 RoPE のドリフト | 13 サイト | **誤報** | — | 対応不要 |
| ✗ | `sparse_flash` の `m_old` ガード | `:3712` | **誤報** | — | 対応不要 |

### 1.7 トラック別の主要訂正（重複を除いて集約）

- **DR-1**: 「FP32 RoPE は P0」「`kv_write` の NaN」「`m_old`」は誤報または到達不能。4 層 Q8 の選定根拠は swap-back の誤用。VRAM 残余は約 1.4 GiB 過大。mscale の位置は参照実装と不一致。
- **DR-2**: 「64 reg 上限」と SASS の 2 倍計上、「L1i 超過」は誤り。結論（FP32 優位）は**支持**。`2612.01267`・`2611.38968` は [要再検証引用]。
- **DR-3**: YaRN 未接続とピン欠如は**正しい**。「1M Plain 38.83 tok/s」は充填なしの値。*Lost in a Few Heads*［W: 2611.21917］はヘッド単位の修復（MiniCPM4.1-8B / Qwen3-8B + SeerAttention-R など）で、**MLA の層単位 Dense フォールバックへの適用は外挿**。RiRoPE `2611.37952` は [要再検証引用]。
- **DR-4**: 2a-mtp の診断は**正しい**（実証済み）。`kInitVerMs` の 2× は誇張。MTP カーネルの原因特定は誤り。RRSw の引用番号の誤帰属。「CUDA 13.0」の誤記。Graft の「Qwen3-235B で +21.8%」は未確認（抄録は LLaMA3.1-8B で 3.22×、Qwen3-14B で EAGLE3-64K 比 +16.6%）。
- **DR-5**: SMEM の解析は**正しい**が、レジスタという条件が欠落。VRAM の基準が誤り。`select_topk` 10× は未計測。Conditional Nodes の CC 要件は未確認。
- **DR-6**: VRAM 表示順序の発見は**最重要の正答**。ただし「Phase 0 に FP16+SR を実装済み」は誤り。Windowed MTP の「<0.8 ms」は誤り。「FoRE（ICLR 2027 査読版）」は [要再検証引用]。Hybrid GQA は「学習不要」で格上げできる（swap-back は B4 重みのまま測定済みのため）。

---

## Section 2: Part I — 完全追加学習なしで今すぐ効く施策ランキング `[L0]` & `[L1]`

> VRAM 差は 1M 確保、FoRE 構成（真の空き ≈1.84 GiB）を基準とする。期待効果のうち [実測] と書いていないものは [推定]。

| 順位 | 技術名 | Tier | 対象指標・期待効果 | 1M VRAM 差 | `sm_70` 適合 | 改修規模 | 対象ファイル・行 | 検証済み論文・OSS |
|---:|---|---|---|---:|---|---|---|---|
| 1 | **VRAM 計測修正 + 256K/512K/1M 充填プロファイル** | L0 | すべての意思決定の前提。1M 充填時の Indexer・TopK・MTP の実コストを確定 | 0 | ◎ | 極小 | `engine.cu:1024, 3547`、`PB_*` プロファイラ | — |
| 2 | **FoRE 2a/2a-mtp の Sampled 修正**（非分岐 → 1b 経路、分岐 → RRSw） | L0 | 32K Sampled 2a-mtp `53.15 → ≥57.8 tok/s`（1b と同値化）、分岐時は `α1+(1−α1)α2 ≥ α1`。無損失 | 0 | ◎ | 小（約 10〜60 LOC + `sampler.cu` 約 40 LOC） | `engine.cu:2678, 2919, 2980-3086`、`sampler.cu:1064-1079` | RSD [W] arXiv:2402.14160、Sequoia [K] 2402.12374、SpecTr [K] 2310.15141 |
| 3 | **YaRN 接続**（ctx>256K で静的、s=4、補正 14..22、mscale 1.1386）+ DFly2/MTP/Indexer 同期 | L0 | >256K の位相が分布外になる状態を解消（1M の RULER/NIAH の前提）。256K 以下は不変 | 0 | ◎ | 小〜中（13 サイト） | `kernels.cuh:952, 981, 1006, 2876, 2915, 3055, 3179, 2417 ほか`、`dfly2_drafter.cuh:176` | YaRN [K] 2309.00071、`rope_scaling.hpp`（社内実装） |
| 4 | **GDN Full FP32 状態**（PR #9 を置き換え） | L0 | 減衰凍結・書込消去・SR の乱歩をゼロに。WY↔seq の差が縮小（DR-2 シミュレーションで 63×）。決定論的。コスト +0.2〜0.3 ms/tok | **+0.07 GiB** | ◎（74 reg、スピル 0） | 小（4 カーネル + blob） | `kernels.cuh:323-390, 430-517, 555-593, 711-850`、`engine.cu:1814-1862` | Lost in Rounding [W] 2611.12127、STEPQuant [W] 2609.38169 |
| 5 | **`blk.64` Sink+Window リング**（S=64, W=2,048）+ **StateCheckpoint にリングを含める** | L0（局所改修） | 1M 確保で −2.12 GiB。`mtp1` は約 1.1 ms で一定。1M 充填で FoRE が使えるようになる。無損失 | **−2.12 GiB** | ◎ | 小〜中 | `engine.cu:930-931, 1794, 1814-1862`、`kernels.cuh:2391-2430, 2464-2560` | MagicDec [K] 2408.11049、LongSpec [K] 2502.17421 |
| 6 | **Indexer の Sink(4)+直近(32) 加算ピン**（548 ブロック） | L0 | 長文で Sink と直近窓が追放される問題、同点が古い順になる偏りを解消。疎 MLA の読込は +7% | +数 MiB | ◎ | 小 | `kernels.cuh:1205-1429, 1582-1805`、`engine.cu:907-908, 983` | StreamingLLM [K] 2309.17453、NSA [K] 2502.11089 |
| 7 | **verify コストモデルの分離**（lin/tree × greedy/sampled）+ `len_b≤1` + `fore_fork_p1≈0.40-0.45` | L1 | 赤字の分岐を抑えて 2a 系を +1〜3% | 0 | ◎ | 小 | `engine.cu:658, 2021-2038, 2229, 2358, 3145` | OPT-Tree [K] 2406.17276、EAGLE-2 [K] 2406.16858 |
| 8 | **`k_gdn_tree_verify` を `launch_bounds(512,2)` に** | L0 | 96 CTA が 1 wave に収まり、木 verify の段差を縮小（実効は要計測） | 0 | ○（64 reg、スピル 28/32 B） | 極小 | `kernels.cuh:430` | — |
| 9 | **V100 専用 mmvq テーブル**（`kIlRows58_70` / `kIl1Rows_70` / `kIlPf_70`） | L1 | ビット完全一致のまま、verify T=5..8 と `lm_head` を数 %〜8% 改善 | 0 | ◎ | 極小（実測生成） | `native_mmvq.cu:3657-3825`（`:3771`） | — |
| 10 | **`c_kv` IQ4_NL / Lloyd-Max 16 値 LUT**（先に fake-quant で A/B） | L0/L1 + 小カーネル | 一様 Q8 の上限 0.00096 nat のうち 20〜45% を 0 GiB で回収 | 0 | ◎（`__shfl_sync` LUT、SMEM +0） | 中（書込 2 + 読込 6 + DFly2 経路） | `hmma.cuh:23-25`、`kernels.cuh:2985-3010, 3115-3140, 3609-3616, 3973-3980 他` | QLoRA/NF4 [K] 2305.14314、TurboQuant [K] 2504.19874、llama.cpp IQ4_NL [K] |
| 11 | **層別 Q4→Q8 感度スキャン → 1〜2 層だけ選択 Q8** | L1 | 測定に基づく選択（swap-back は使わない） | +0.125〜0.5 GiB | ◎（`KV_Q8` テンプレートは既存） | 小（層別フラグ + DFly2 経路） | `engine.cu:695, 869, 1370-1375, 1542-1567, 2150` | KVTuner [K] 2502.04420 |
| 12 | **層別の非均一 Top-K（K_l、平均 512 維持）+ 盲目層プロファイル** | L1 | 盲目層へ予算を寄せて長距離リコールを改善 | +2 MiB | ◎ | 小 | `kernels.cuh:18`、`engine.cu:1451, 1562` | Lost in a Few Heads [W] 2611.21917、PyramidKV [K] 2406.20653 |
| 13 | **Indexer スカラー校正**（`w_{l,h}`, `β_{l,h}`, `α_nope,l`、計 144 floats） | L1 | ReLU による硬いゼロ化を救済し、ヘッド重みを近似的に復元 | <1 KiB | ◎ | 小 | `kernels.cuh:989-1196` | DeepSeek-V3.2 [K] 2512.02556 |
| 14 | **CPU SAM / Suffix ドラフト + Graft 型の接ぎ木** | L0 | コード・RAG・反復 CoT で +10〜50%（ドメイン依存）。リングの長距離コピーの盲点を補完 | 0 | ◎（CPU） | 中（約 200 LOC） | `fore_round` のドラフト段 | SAM-Decoding [K] 2411.10666、SuffixDecoding [K] 2411.04975、Graft [W] 2605.20104 |
| 15 | **`fore_round` の `wait_async_gdn()` を verify 直前まで遅延** | L0 | GDN コミットをドラフトの裏に隠す（`:1769` の本来の意図） | 0 | ◎ | 小（エイリアシング監査が必須） | `engine.cu:2588, 2454-2463` | — |
| 16 | **全体 Top-K 拡大**（512→768/1024） | L0 | Dense 近似の改善。注意計算は 1.5〜2×、DFly2 の τ は再計測 | +数 MiB | ◎ | 小 | `kernels.cuh:18` 他 | — |
| 17 | **防御的な飽和クランプ群 + BF16 NaN 修正** | L0 | 異常時の NaN 汚染を防ぐ保険 | 0 | ◎ | 極小 | 1.6 の P2/P3 行 | — |

**Part I の実行上の注意**: 3（YaRN）、10（IQ4_NL）、11（選択 Q8）は **DFly2 が同じ MLA 読込カーネルとフラグを共有している**ため、ターゲットと DFly2 を同時に切り替えないと τ が崩壊する（無損失のまま速度だけ落ちる）。

---

## Section 3: Part II — エンジン大改修で精度・速度・VRAM を取り返す施策ランキング `[L2]`

| 順位 | 技術名 | 対象指標・期待効果 | 1M VRAM 差 | `sm_70` 適合 | 改修規模 | 対象ファイル・行 | 文献・OSS |
|---:|---|---|---:|---|---|---|---|
| 1 | **`idx_scores` のストリーミング Top-K + 排他スクラッチアリーナ** | 1M Prefill のメモリ壁を解消し、チャンク拡大も可能に | **−0.48〜−1.0 GiB** | ◎ | 中 | `engine.cu:816-1018, 982, 3532-3535` | StreamIndex [W] 2605.02568（H200/Triton、Indexer 単体の合成評価） |
| 2 | **`select_topk` の多 CTA 化 + Score への Pass-0 融合**（**1M 充填計測の後に**） | 1M 充填時の TopK レイテンシ（推定 2〜12 ms/step）を <0.5 ms に［推定］ | +2 MiB | ◎ | 中 | `kernels.cuh:1151-1429`、`engine.cu:1440-1452` | — |
| 3 | **`idx_pooled` Row-INT8**（+ `dp4a` スコア） | 1M 充填の Indexer 読込 1.43 → 0.74 ms。選択の再現率は L1 で検証 | **−0.48 GiB** | ◎ | 中 | `engine.cu:876`、`kernels.cuh:929-1196` | — |
| 4 | **Hybrid MLA+GQA（教師 GQA を学習なしで差し戻す）L35 → L27/L47** | 1 GiB あたり KL 回復が一様 Q8 の約 10×（dev50: L35 +0.00226, L27 +0.00251, L47 +0.00243、非加算） | +0.56〜0.70 GiB/層 | ◎（SMEM 壁を回避） | 中〜大（層別 `ly.is_mla`、GQA-QSA 経路の再利用） | `engine.cu:858`（`is_mla` 全体フラグ）、KV 確保、DFly2 ペア層は対象外 | FINDINGS F16-5（社内実測） |
| 5 | **MLA デコードの占有率改善**（splits ≤65、`launch_bounds(256,2)`、SMEM エイリアシング + K-tiling） | T=1 の SM 遊休 60% を解消し 2 CTA/SM に。Top-K 拡大や R=512 化でも速度を維持 | 0 | ○（128 reg・スピル 0 は確認済み、K-tiling は要実装） | 中 | `kernels.cuh:30, 3783-4295` | FlashMLA [K] |
| 6 | **sm_70 W4A16 verify GEMM**（`mma.sync.m8n8k4` + オフライン再配置 + `lop3`、`Q4_K/Q5_K/Q6_K`） | verify T=6..8 を約 37〜44 → 26〜30 ms［推定］。投機モード全体で +15〜30% | 0 | ◎（HMMA.884 を確認） | 大 | `qsa27b_hmma.cuh` 全面、`engine.cu:1175-1231` | Marlin [K] 2408.11743、FLUTE [K] 2407.10960、CUTLASS SM70 [K] |
| 7 | **`blk.64` MTP カーネルの再設計**（dense を残す場合） | トークン並列 warp + warp 単位 softmax で SHFL/SFU 律速を解消 | 0 | ◎ | 中 | `kernels.cuh:2464-2560` | — |
| 8 | **盲目層の全 1M Dense MLA フォールバック** | RULER の切り札。HBM 下限 0.705 ms/層、実効 1.1〜3 ms/層［推定］。**全走査用に split を 80〜160 へ拡張が必須** | 0 | ○ | 中 | `kernels.cuh:3799-` | Lost in a Few Heads [W]（ヘッド単位からの外挿） |
| 9 | **混合解像度 Indexer**（盲目層だけ B=1/B=2 の INT8） | 平均プーリングによる 6 dB の希釈を根治。Row-INT8 化の後なら VRAM 中立 | −0.1〜+0.03 GiB | ◎ | 中 | `kernels.cuh:929-987` | LRSA [W] 2611.27233 |
| 10 | **`k_rope` Q8 → 4-bit**（IQ4_NL / FreqFold 前段） | 1M で −2.0 GiB の大きな梃子。ただし 32 要素ブロック内で周波数が混在し、YaRN 下でリスク。**NIAH ゲートが必須** | **−2.0 GiB** | ◎ | 中 | `kernels.cuh:3052-3090, 3606-3645 他` | YouZhi [L] 2606.05868 |
| 11 | **`inv_rms` FP16 化** | 有界 `(0,1000]` なので安全とみられる。A/B で確認 | −0.125 GiB | ◎ | 小 | `engine.cu:874` | — |
| 12 | **論理 → 物理ブロック表 + 木コミットのゼロコピー化**（`k_mla_kv_compact_tree` 撤廃） | FoRE commit の差（0.45〜0.76 vs 0.17 ms）を縮小 | 0 | ◎ | 中〜大 | `engine.cu:2465-2476`、`kernels.cuh:3218` | PagedAttention [K] 2309.06180 |
| 13 | **局所融合**（`add_rms+quant`、GDN ab+conv+seq、MLA prep+bmm）+ Graph Conditional Nodes | 起動ギャップを 0.4〜1.0 ms/step 削減［推定］。Conditional Nodes の sm_70 動作は要実機確認、CUDA 12.x を維持 | 0 | ○ | 中〜大 | `engine.cu:1251-1688` | NVIDIA blog（Conditional Nodes） |
| 14 | **DFly2 Q4_K 化**（PR #11） | 1M で +0.65 GiB を回収。τ とパリティを確認 | **−0.65 GiB** | ◎ | 中 | `dfly2_drafter.cuh:441-548` | — |
| 15 | **TreeWY**（3 枝以上に拡張するときだけ） | 多枝木の GDN 検証 | 0 | ○ | 大 | `kernels.cuh:430-517` | TreeWY [W] 2608.20961 |

**明示的に却下する L2**（Section 5 も参照）: ctx≤1M での PCIe オフロード（ShadowKV 型 / MTP KV / NEO 型）、全層を 1 つにまとめる永続メガカーネル、`IQ4_XS` への `lop3`、ヘッド別 Top-K、QJL・GEAR の `c_kv`（SMEM 超過）、PolarQuant（SFU 律速）、R=640（SMEM 107,968 B）。

---

## Section 4: Part III — モデル大改修で精度限界を突破する施策ランキング `[L3]`

| 順位 | 技術名 | 対象指標・期待効果 | 1M VRAM 差 | 学習コスト | 前提 | 文献 |
|---:|---|---|---:|---|---|---|
| 1 | **128K–512K プレフィックスキャッシュによる Indexer + MLA の Tail-FT**（DSA Stage 1 Dense Warm-up → Stage 2 Sparse、YaRN 有効） | 128K 構造化検索 `215/240`（−5.0 pt）→ ≤−1.0 pt。1M（選択率 0.195%）での選択崩壊を予防。**RULER への梃子として最大** | 0 | 1×A100/H100/B200 で 10〜25 GPUh［DR-6 推定］ | Wave 0 の YaRN 接続と同じ RoPE 定義で学習すること | DeepSeek-V3.2 [K] 2512.02556、SeerAttention-R [K] 2506.08889 |
| 2 | **Output-Aware / Hessian 重み付き Cholesky RRR + 4 層ピンポイント `r=512`**（L27/31/43/47） | V 側が支配する残差（75〜85%）を直撃し、KL −0.001〜−0.003［推定］。カーネル改修ゼロ（SMEM ≤ 93,632 B） | +0.352 GiB | 2×V100 で 5〜8 GPUh | 層別ランクのディスパッチは既存 | SVD-LLM V2 [K] 2503.12340、Palu [K] 2407.21118 |
| 3 | **Opal On-Policy 自己蒸留**（GDN の S_t ドリフト） | 自己生成した長い軌跡での劣化を抑え、コード・長文思考・τ を向上 | 0 | 2×V100 で 12〜20 GPUh | **FP32 状態化（Wave 0）の後**に行う（数値ドリフトと学習ドリフトを分離するため） | Opal [L] 2609.31947 |
| 4 | **DFly2 Phase 6**（5 層 Track B + EAGLE-3 の 3 層特徴融合 + SpecOPD + FoRE 可視プレフィックス学習） | DFly2 の τ を MTP 水準へ。64K 以上で FoRE が要らなくなる可能性 | +0.03 GiB（融合分。Q4_K なら純減） | 15〜30 GPUh | Wave 1 のピン留め・YaRN 後の分布で学習 | EAGLE-3 [K] 2503.01840、HASS [K] 2408.15766、SpecOPD [L] 2611.02846、DFly2 [W] 2611.34776 |
| 5 | **QSA v3 Indexer の再蒸留**（B=1/2、`concat(Max,Min,Avg)`、学習済みヘッド重み） | 1 で足りない場合の根本解 | 設計次第 | 大 | 1 の結果次第 | SeerAttention-R [K]、NSA [K] |
| 6 | **`k_rope` の FreqFold / dr 4→2 圧縮** | 1M で −2.1 GiB（Part II-10 の学習版） | −2.1 GiB | 中〜大 | `mla_rope_heads==n_head_kv` の制約解除 | TransMLA [K] 2502.07864、YouZhi [L] |
| 7 | **Hybrid GQA 層の再調整**（Part II-4 で不足した場合の `o_proj` LoRA 再調整） | 差し戻した層と隣接 MLA 層との整合 | — | 2×V100 で約 4h | Part II-4 の後 | — |
| 8 | **均一 `r=512`**（PR #10 Track 2-min） | 2 に劣後する（既に r512 の L35/51/63 には効かない） | +1.125 GiB | 中 | 2 で不足した場合のみ | — |

**L3 で却下**: CLA 8 ペア（`+0.5 GiB` 肥大 + Step-0 MSE 13×）、GDN↔QSA の層タイプ変換、DoLa/SLED（`lm_head` 1.7 ms × 層数）、未学習のまま Loop 化、`R=640`、SSMax の事前学習。

---

## Section 5: Part IV — 却下・要注意リスト

### 5.1 `sm_70` 非適合・Negative-ROI の罠

| 項目 | 理由 | 出典トラック |
|---|---|---|
| 一様 16 層 `c_kv` Q8（FoRE 構成、Wave 2 前） | 真の空き 1.84 GiB に対して +3.00 GiB → OOM。1 GiB あたりの効率も最低 | DR-1/DR-5 → 却下 |
| swap-back の上位層を「Q8 化対象」に流用 | 量子化感度ではない（誤用） | DR-1/DR-6 |
| FP64 RoPE 化を P0 扱い | 参照実装の数値から外れる。誤差は学習時と同条件 | DR-1 |
| 毎ステップ動的 absmax による GDN 状態量子化 | scale–state のフィードバックで発散 | DR-2（同意） |
| Kahan 補償型の GDN 状態 | FP32 に完全劣後（レジスタ・帯域とも） | DR-2（同意） |
| Quest の min-max を凍結済み Indexer にそのまま適用 | 包絡線のバイアス + ブロック内 RoPE の非可換性 | DR-3（同意） |
| ヘッド別 / KV グループ別の Top-K | 共有 KV の MLA で帯域が 2.3〜13.7× に爆発 | DR-3（同意） |
| 生の L1 `top_p`（未正規化 ReLU 和） | 26 万ブロックのノイズで常に `K_max` に張り付く | DR-3（同意） |
| 層間インデックス再利用（無検証のまま） | 間に 3 GDN + 3 FFN が挟まり、節約は 0.09 ms/層しかない | DR-3（同意） |
| ctx≤1M の PCIe オフロード全般 | 因果依存で隠蔽できず、HBM に収まる | DR-5（同意） |
| 全層永続メガカーネル | 最悪層に引きずられて 1 CTA/SM になる | DR-5（同意） |
| `--fore-mtp-shortlist`（48K） | 全 4 対の比較で純減（τ −5〜13%） | DR-4［実測］ |
| DFly2 を混ぜた DIVERSED / Judge / Typical 受理 | 無損失のパリティ契約に違反 | DR-4（同意、オプトイン限定） |
| QSA `snap_top_blocks` の `blk.64` への流用 | VRAM を回収できず、層・時刻・射影も不一致 | DR-4（同意） |
| DoLa / SLED | `lm_head` の多重射影で −20〜35% | DR-6（同意） |
| CLA 8 ペア / GDN→QSA 変換 / R=640 | VRAM 増、構造崩壊、SMEM 超過 | DR-6/DR-1（同意） |

### 5.2 既存実装との重複（再提案しないもの）
- Cholesky 白色化 RRR、2×2 SO(2) RoPE 位相整列、Exact KNorm、共有直交回転 R、8 層 `o_proj` LoRA、FoRE 1a〜2a-mtp、`blk.64` の Q8 KV、Flash-Decode、`Gemm::init` 回収（いずれも実装済み）。
- QuaRot 単体の追加は不要（B4 は全次元 Haar 回転済み、`train_phase1_local.py:522-526`［コード検証］）。

### 5.3 Citation 要再検証フラグ（`[要再検証引用]`）

**本監査で実在を確認できなかったもの（外部に引用する前に必ず一次確認）**

| 引用 | 出典トラック | 問題 |
|---|---|---|
| arXiv:2612.01267 *How Do RNNs and Transformers Divide Labor* | DR-2 | 検索で見つからない。12 月初頭（2〜3 日前）の ID で、極めて新しいか存在しない。類似の実在論文は arXiv:2606.20936（Olmo Hybrid のトークン単位比較） |
| arXiv:2611.38968 *Joint KV-Cache and Recurrent-State Quantization* | DR-2（台帳 S48） | 見つからない。「検索は KV 律速、推論は GDN 状態律速」という主張の根拠が未確認 |
| arXiv:2611.37952 *RiRoPE*（256K RULER −21.24 pt） | DR-3 | 見つからない。数値の主張も未確認 |
| *FoRE (Fork and Regenerate), ICLR 2027 査読版* | DR-6 | 公開ソースが見つからない。社内 PR #8 の設計名とみられる |
| RRSw = arXiv:2401.06706 | DR-4 | **誤帰属**。RRSw の原典は RSD（Jeon+ 2024, arXiv:2402.14160）で、2401.06706 は MCSD |
| Graft「Qwen3-235B で EAGLE-3 比 +21.8%」 | DR-4 | 論文の実在は確認（2605.20104）。抄録の数値は LLaMA3.1-8B で 3.22×、Qwen3-14B で EAGLE3-64K 比 +16.6%。235B の数値は未確認 |
| FlagRot「Qwen3.8-27B で KL 13〜89% 削減」 | DR-1 | 論文の実在は確認（2611.03992）。抄録で確認できたのは 12 モデルの KL 18.7→12.4×10⁻³（2.5 bit）。Qwen3.8-27B の数値は未確認 |
| DFly2 = 「DFly2 & AngelSpec」 | 台帳 S16 | DFly2（2611.34776）は実在。AngelSpec は別論文（2607.25852）で、関係は未確認 |
| 2608.30320 の「256K ネイティブ → YaRN で 1M」 | DR-2 | 論文の実在は確認（Qwen3.8-**Flash**-Next 125B-A6B のアーキテクチャ論文）。27B の RoPE 仕様はこの論文からは未確認。`rope_scaling.hpp` の既定値 `orig_ctx=262144` は社内側の根拠 |
| *Lost in a Few Heads* の MLA 層単位への転用 | DR-3 | 論文の実在は確認。原論文はヘッド単位で GQA 系モデル（MiniCPM4.1-8B、Qwen3-8B + SeerAttention-R）が対象。MLA 層単位への転用は外挿 |
| FlashSpec（Mattral/FlashSpec） | DR-4 | リポジトリは実在。Triton 実装で、SRAM は語彙数に依存しない O(BLOCK)。「O(1)-SRAM 検証で傾き 7.59→5.8 ms/T」は未確認で、sm_70 では CUDA への移植が必要 |
| 「Conditional Graph Nodes は CC≥7.0 でネイティブ」 | DR-5 | CUDA のバージョン要件は確認できたが、CC 要件は確認できず。実機で確認すること |

**本監査で実在を確認したもの [W]**: 2611.21917（Lost in a Few Heads）、2611.12127（Lost in Rounding）、2608.20961（TreeWY）、2609.38169（STEPQuant、Qwen3.8-27B を評価に含む）、2608.30320（Qwen3.8-Next）、2605.20104（Graft）、2611.34776（DFly2）、2611.03992（FlagRot）、2605.02568（StreamIndex）、2611.27233（LongCat Recall Sparse Attention = LRSA）、2402.14160（RSD）。

**較正上の注意**: 2609.38169 のように 5 桁目が大きい ID（3xxxx）でも実在する。ID の数字が大きいことだけを捏造の証拠にしてはいけない。

**未検証のまま残るもの**: 台帳 [L]（S30〜S69：DAMP 2608.27513、2610.15139、LeapQuant 2609.38166、SinkState 2611.14246、2610.15709、AdaRoPE 2607.19363、YouZhi 2606.05868、SpecOPD 2611.02846、Opal 2609.31947 など）。台帳そのものが AI 編纂なので、外部文書に引用する前に一次確認すること。DR-2/3/6 にある 2611.34051、2611.33257、2611.32039、2606.06034、2605.22791、2605.08587、2611.31094、2611.39694、2609.22884、2609.20888、2603.12201、2611.12956、2611.03768、2602.03560、2610.04635、2609.26368、2606.06467、2611.16072、alphaXiv 2609.37988、2605.15250、2608.02691、2611.26106、2604.19021、2512.22219、2610.03027、2603.16435、2601.01972、2606.15378、2610.19709 も、本監査では未検証。

---

## Section 6: Part V — 統合実行ロードマップ（累積収支モデル付き）

### 6.0 ベースライン（真値）

| 指標 | 値 | 種別 |
|---|---|---|
| 1M 確保・FoRE 構成の実効空き VRAM | **≈1.84 GiB**（DFly2 単体構成は ≈4.33） | 実測から補正 |
| 1M 確保・p=169 の速度 | FoRE 1b 61.22 / 2a-mtp 60.65 / DFly2 p5 49.94 tok/s | 実測 |
| 64K 充填の速度 | DFly2 p5 50.73 / FoRE 2a-mtp 43.77 / FoRE 1b 41.93 tok/s（`n_gen=32`） | 実測（低信頼） |
| 32K Sampled の速度 | FoRE 1b 57.83 / 2a-mtp 53.15 / 2a 48.04 tok/s | 実測 |
| 1M 充填 | **未計測** | — |
| 精度（封印 `test100`） | Macro KL 0.02761 / Top-1 92.80% / recall Top-1 87.36% | 実測 |
| 128K `qsa-bench-240` | 215/240（Dense 227/240） | 実測 |

### 6.1 Wave 0 — 即時の P0 修正（1〜3 日、V100 単機）

| 施策 | 検証ゲート |
|---|---|
| P0-0: VRAM 表示の修正 | 表示値 = 実際の残量 |
| P0-5: 256K/512K/1M 充填プロファイル（`PB_*`：Indexer score、`select_topk`、MLA、`mtp1`、GDN） | 項目別の ms 表が取れること |
| P0-1/2: Sampled FoRE の修正（非分岐は 1b 経路、分岐は RRSw） | 小語彙での全列挙 TV < 1e-6、32K Sampled 2a-mtp ≥ 57.5 tok/s |
| P0-3/4: YaRN 接続（ctx>256K で静的）+ DFly2/MTP/Indexer 同期 | 256K 以下でビット不変、512K/1M の NIAH/RULER で改善、DFly2 の τ が維持されること |
| GDN Full FP32（PR #9 を v3 に改訂） | `--serve` と one-shot の 128t greedy 一致率、16K〜32K `<think>` の完走率と長さ、`PB_GDN_RECUR` |
| P2 群: 防御的クランプ・NaN 修正 | NaN の注入テスト |

**累積収支**［推定］
- 空き VRAM: 1.84 → **≈1.77 GiB**（FP32 の +0.07）
- 速度: Plain/FoRE は −0.5〜1%（FP32）。32K Sampled 2a-mtp は +8〜9%
- 精度: >256K の RoPE が分布外になる問題を解消（1M の RULER 上昇幅は計測で確定）、長文思考の安定性向上

### 6.2 Wave 1 — 学習なしの最適化（1〜2 週間）

| 施策 | 検証ゲート |
|---|---|
| `blk.64` リング（S=64, W=2,048）+ StateCheckpoint への包含 | 8K/32K/64K/128K で τ の劣化 < 2%、Needle コピーのプロンプト、RESUME のビット一致 |
| Indexer の加算ピン（548） | RULER の NIAH-MK/VT、DFly2 の τ |
| verify コストモデル分離 + 分岐ゲート、`tree_verify` の 1 wave 化、mmvq の V100 テーブル | 14 問 + 32K の tok/s |
| `c_kv` IQ4_NL（先に fake-quant） | dev100 → test100 で ΔKL < 0 かつ recall Top-1 ≥ 87.36%、DFly2 の τ |
| 層別 Q8 感度スキャン → 選択 Q8（1〜2 層） | 測定上位だけを採用 |
| 層別 K_l + Indexer スカラー校正 | 128K `qsa-bench-240`、RULER |
| SAM/Suffix + Graft | ドメイン別の tok/s |

**累積収支**［推定］
- 空き VRAM: 1.77 +2.12（リング）−0.25〜0.5（選択 Q8）= **≈3.4〜3.6 GiB**
- 速度: 64K 充填の FoRE 1b は `mtp1` 3.78→約 1.1 ms で約 44〜47 tok/s（τ 次第で DFly2 50.7 にはまだ届かない可能性あり → ルーターで DFly2 を選ぶ）。1M 充填の FoRE は `mtp1` 約 45 ms → 約 1.1 ms で**初めて実用圏**に入る。verify は +3〜8%（mmvq）
- 精度: Macro KL −0.0002〜−0.0005（IQ4_NL + 選択 Q8）、recall Top-1 +0.5〜1.5 pt、RULER 長文で改善（ピン + K_l）

### 6.3 Wave 2 — エンジン大改修（3〜6 週間）

| 施策 | 検証ゲート |
|---|---|
| `idx_scores` のストリーミング + アリーナ（+0.48〜1.0）、`idx_pooled` Row-INT8（+0.48、Top-512 の Jaccard ≥ 0.98）、`inv_rms` FP16（+0.125） | 各施策の A/B |
| `select_topk` の多 CTA 化（Wave 0 の実測で 1 ms/step 超が確認された場合） | 1M 充填のプロファイル |
| MLA デコードの占有率改善（`launch_bounds(256,2)`、エイリアシング、K-tiling、splits≤65） | MLA 時間の短縮 |
| W4A16 `m8n8k4` verify GEMM | verify(T=6) の短縮、ロジットのパリティ（ビット一致はしないため KL/Top-1 で評価） |
| **Hybrid GQA 差し戻し L35 →（必要なら）L27** | test100 の ΔKL、DFly2 ペア層（L51/55/59）には触らない |
| （任意）`k_rope` 4-bit | 128K〜1M の NIAH ゲート |

**累積収支**［推定］
- 空き VRAM: 3.4〜3.6 +1.1〜1.6（回収）= 4.5〜5.2 → Hybrid L35+L27 −1.27 → **≈3.2〜3.9 GiB**。一様 `c_kv` Q8（+3.0）は Hybrid と排他になるため、**Hybrid を優先**する
- 速度: verify の短縮で投機モード全体が +15〜30%。1M 充填では Indexer/TopK 改修で −1〜5 ms/tok
- 精度: Hybrid L35+L27 で KL −0.002〜−0.004（dev50 ベース、非加算 → test100 で確定）

### 6.4 Wave 3 — モデル大改修（クラウド A100/H100/B200 で 25〜55 GPUh）

| 施策 | 検証ゲート |
|---|---|
| Indexer + MLA の Tail-FT（YaRN 込み） | 128K で ≤ −1.0 pt、1M NIAH で高リコール |
| Output-Aware SVD + ピンポイント r512（+0.352 GiB） | dev100 の KL と recall |
| Opal On-Policy 自己蒸留 | 長文思考、コード |
| DFly2 Phase 6 + EAGLE-3 融合 + Q4_K（−0.65 GiB） | τ、1M 充填の tok/s |

**累積収支**［推定］
- 空き VRAM: 3.2〜3.9 −0.35 +0.65 = **≈3.5〜4.2 GiB**
- 速度: DFly2 の τ を MTP 水準へ近づけ、1M 充填でも 50〜60 tok/s を狙う
- 精度: Macro KL < 0.025、128K の構造化検索の差を ≤ 1 pt

### 6.5 依存関係（実行順序の不変条件）

1. **P0-0/P0-5（計測）が先**。Wave 2 の 2・5（TopK・MLA 占有率）は、実測でボトルネックと確認できた場合だけ着手する。
2. **YaRN 接続（Wave 0）が、Indexer Tail-FT（Wave 3）と DFly2 Phase 6 の学習より前**。学習と推論で RoPE の定義を一致させるため。
3. **FP32 状態（Wave 0）が Opal（Wave 3）より前**。数値ドリフトと学習ドリフトを分離するため。
4. **リング（Wave 1）は StateCheckpoint への包含とセット**。そうしないと RESUME でサイレントに壊れる。
5. **MLA の読込フォーマット変更（IQ4_NL・選択 Q8・YaRN）はターゲットと DFly2 の経路を同時に**。

---

## 付録 A: 本監査の再現手順（`sm_70` コンパイル検証）

```bash
NV=/usr/local/cuda-12.9/bin/nvcc   # CUDA 13 は sm_70 を廃止しているため 12.x を使う
# 1) ヘッダ全体: echo '#include ".../qsa27b_kernels.cuh"' > t.cu
$NV -arch=sm_70 -O3 -std=c++17 --ptxas-options=-v -cubin -o t.cubin t.cu -I engine/include
#    → k_gdn_seq 64reg/0spill, k_gdn_tree_verify 88reg, k_gdn_wy_recur 129reg/45,056B smem,
#      k_qsa_mla_decode_splitk_wmma<512,…> 147–152reg, k_mtp_flash_decode_part 61–63reg/0spill,
#      k_qsa_v2_select_topk 38reg/8,352B smem
# 2) k_gdn_seq 4 変種（BF16 / FP32 / FP16-RN / PR#9 v2 FP16-SR）を単体抽出して
#    ptxas -v と cuobjdump -sass で命令数（アドレス行 /*xxxx*/ のみ数える）、BRA/STL/LDL/F2F を比較
# 3) 境界の感度: k_gdn_tree_verify を (512,2) に → 64reg, spill 28/32B
#                MLA decode を (256,2) に → 128reg, 0 spill
# 4) PTX: mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 → HMMA.884.F32.F32.STEP0..3
```

## 付録 B: 本監査で使用した Web 一次確認先
- [Lost in a Few Heads (arXiv:2611.21917)](https://arxiv.org/pdf/2611.21917)
- [Lost in Rounding (arXiv:2611.12127)](https://arxiv.org/pdf/2611.12127)
- [TreeWY (arXiv:2608.20961)](https://arxiv.org/pdf/2608.20961)
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/pdf/2609.38169)
- [On the Design of Qwen3.8-Next Architecture (arXiv:2608.30320)](https://arxiv.org/pdf/2608.30320)
- [Draft Less, Retrieve More / Graft (arXiv:2605.20104)](https://arxiv.org/pdf/2605.20104)
- [DFly2 (arXiv:2611.34776)](https://arxiv.org/pdf/2611.34776) ／ [AngelSpec (arXiv:2607.25852)](https://arxiv.org/pdf/2607.25852)
- [FlagRot (arXiv:2611.03992)](https://arxiv.org/pdf/2611.03992)
- [StreamIndex (arXiv:2605.02568)](https://arxiv.org/abs/2605.02568)
- [LongCat Recall Sparse Attention (arXiv:2611.27233)](https://arxiv.org/pdf/2611.27233)
- [Recursive Speculative Decoding (arXiv:2402.14160)](https://arxiv.org/abs/2402.14160)
- [FlashSpec kernels docs](https://flashspec.readthedocs.io/en/latest/kernels/)
- [NVIDIA: Dynamic Control Flow in CUDA Graphs with Conditional Nodes](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes)
- 未発見: arXiv:2612.01267 / 2611.38968 / 2611.37952、FoRE (ICLR 2027)

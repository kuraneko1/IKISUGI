# DeepResearch Track 5 (DR-5): Volta V100 32GB (`sm_70`) における主要エンジン大改修レポート
## — カーネル・ページング・CPU オフロード・システム設計による「高精度 × 高速」の同時解放 —

- **作成日**: 2026-12-02
- **対象ハードウェア**: 単一 NVIDIA Tesla V100-PCIE-32GB (`sm_70`, 80 SMs, FP16 Tensor Core 112 TFLOPS [SXM2: 125 TFLOPS], HBM2 900 GB/s [実効 ~720–800 GB/s], L2 6 MB [2.155 TB/s], Shared Memory 最大 96 KiB/SM [128 KiB L1/SMEM 統合], PCIe 3.0 x16 [理論 15.75 GB/s / 実効 ~12.0 GB/s])
- **対象リポジトリ（Read-Only 監査）**: `/home/ryu/projects/IKISUGI-phase0` (`strata-qsa27b`, コミット `f16e1996`)
- **対象モデル構成**: `Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W`（48 GDN + 16 QSA v2 MLA [`avg_rank=384, max_rank=512`, `H=24, HKV=4, HD=256, n_rot=64`, `kQsaBlock=4, kQsaTopBlocks=512`] + native MTP `blk.64` [`Q6_K/Q8_0`], `N=5120, FF=17408, vocab=248320`）
- **分類基準**:
  - `[L0: 完全追加学習なし]`: ランタイム設定・切替・即適用可能な無学習変更
  - `[L1: キャリブレーションのみ]`: 実機ベンチテーブル採取・オフライン量子化キャリブレーション等（モデル重み学習なし）
  - `[L2: エンジン大改修]`: CUDA カーネル刷新・VRAM 管理/ページング・オフライン重み再配置・CUDA Graph 改修
  - `[L3: モデル大改修]`: モデル構造・再蒸留・量子化形式変更等を伴う施策（エンジン改修によって初めて解放されるもの）

---

## エグゼクティブ・サマリー

### 1. 現行 `IKISUGI-phase0` 実測ベースラインと構造的ボトルネック

実機ベンチマーク（`docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/raw_logs/05_bench_32k_64k_1m_p5.txt`）および `engine/src/qsa27b/` ソース監査から、V100 32GB における精度と速度を同時に縛っている **4 つの構造的ボトルネック** が確定した。

1. **Verify (`T=6..8`) の `+2.2〜2.5 ms/tok` 線形劣化（`24.7 ms` @ `T=1` → `32.7–37.5 ms` @ `T=6` → `42.4–43.9 ms` @ `T=8`）**:
   - 重み総量 `15.00 GiB` の純粋な HBM2 転送下限は **`~20.1 ms`**（実効 `750 GB/s` 基準、理論 `900 GB/s` で `17.9 ms`）。重み読み出し量は `T=1` でも `T=8` でも同一であるにもかかわらず、`native_mmvq` (`__dp4a`) は `sm_70` の **INT32 パイプ競合**（`IDP4A` と `LOP3`/`SHF`/`PRMT` が同一の 64 INT32 コア/SM を奪い合う）およびサブブロック復元・レジスタ圧迫で計算律速に陥っている。
   - 現行の Tensor Core 検証カーネル `k_hmma_verify_gemm`（`qsa27b_hmma.cuh`）は `wmma 16x16x16` を用いており、`T=6..8` で **N 方向の 50–62.5% をゼロパディングで浪費** し、かつ毎 `K=16` で `s_W` への SMEM 往復と冗長なスケール復号を行うためデフォルト無効（`use_hmma_verify=false`）となっている。
2. **1M コンテキスト時の VRAM 枯渇構造（空き `3.23 GiB` / MTP 込み）**:
   - `qsa27b_engine.cu:init()` は 1M 確保時に、実充填 64K ですでに `3.90 ms`（1M では `~47–60 ms` で使用不能）となる dense MTP KV（`kc_mtp`/`vc_mtp`）に **`2.125 GiB`** を丸ごと静的確保し、さらに排他利用されるプリフィル用スクラッチ（特に `idx_scores` 単体で **`512 MiB`**）を個別に `cudaMalloc` して **`~1.42 GiB`** を固定占有している。
3. **`k_qsa_mla_decode_splitk_wmma` の 96 KiB SMEM 崖と SM 遊休**:
   - `mla_flash_wmma_smem_bytes<R>()`（`qsa27b_kernels.cuh:3784`）は `R=512` で **`93,632 B`（91.44 KiB）** に達し、V100 上限 `98,304 B`（96 KiB）ギリギリで **1 CTA/SM（ワープ占有率 12.5%）** に強制固定される。さらに `kMlaDecSplits=32` のため `T=1` では **80 SM 中 48 SM（60%）が完全遊休** となる。
4. **1M 実充填時の Indexer TopK 崩壊**:
   - `k_qsa_v2_select_topk`（`qsa27b_kernels.cuh:1205`）は `T` 個の CTA（`T=1..8` で 90–98.75% の SM が遊休）のみで `scores`（1M で `262,144` 要素）を **4 パス** 走査するため、1M 実充填時に TopK だけで `~5.3 ms/step` 規模のボトルネックとなる。

### 2. 本調査の最重要結論（好循環アーキテクチャ）

- **結論①（VRAM 解放で精度を直接買う — PCIe オフロード不要論）**:
  `MTP KV` の 8K–16K スライディングリング＋Sink 化（**`+2.10 GiB`**）、スクラッチアリーナ共有＋`idx_scores` タイル化（**`+0.85–1.05 GiB`**）、`idx_pooled` Q8_0/INT8 化（**`+0.47–0.49 GiB`**）、`mla_k_inv_rms` FP16 化（**`+0.125 GiB`**）により、1M 確保時の空き VRAM は **`3.23 GiB → ~6.88 GiB`（`+3.65 GiB` 増）** へ拡大する。これにより **`mla_c_kv` の `Q4_0 → Q8_0` 格上げ（`+3.00 GiB` @ `R=384`）が 100% V100 HBM2 内に収まる**（さらに `Q8_0` + `R=512` の同時導入 `+5.125 GiB` も条件付きで収まる）。
- **結論②（`ctx <= 1M` での ShadowKV 型 PCIe 3.0 KV オフロードは明確に REJECT）**:
  敵対的 Roofline 監査の結果、QSA 層 `L` の `top_blocks[L]` は直前 3 層 GDN の出力 `h_L` が確定するまで得られない**因果依存の壁**があるため、GDN 計算（`1.2–1.6 ms`）の裏に PCIe 転送を隠蔽できない。加えて 512 散在ブロック × 16 層の Scatter-Gather は `3.5–7.0 ms/step` の露出ストールを生む。VRAM 回収で `Q8_0` が HBM2 内に収まる（`~0.35 ms/step`）以上、`ctx <= 1M` での Host RAM オフロードは合理性がない（`ctx = 2M–4M` 拡張専用と位置付けるべき）。
- **結論③（Verify `T=6..8` を `22–26 ms` へ短縮する真の `sm_70` W4A16 設計）**:
  `wmma 16x16x16` を捨て、PTX `mma.sync.aligned.m8n8k4`（`HMMA.884`, `SM70_QuadPair 4x1` 構成で **`M=32, N=8, K=4` をネイティブ実行**）＋ Marlin/BitBLAS 型のオフライン重み再配置＋`lop3.b32` レジスタ直展開を採用することで、`N=16` パディング浪費（50%）と `s_W` SMEM 往復を同時撤廃できる。**ただし `IQ4_XS` は非線形 LUT のため `lop3.b32` 適用不可（REJECT）**であり、`Q4_K`/`Q5_K`/`Q6_K` への限定適用またはモデル重みの均等量子化統一（`[L3]`）が鍵となる。
- **結論④（全層 Persistent Megakernel は `sm_70` で REJECT、CUDA Graphs + Conditional Nodes + 局所融合が最適解）**:
  MPK（OSDI 2026）や HazyResearch Megakernel は Hopper の TMA/WGMMA/DSMEM 前提であり、`sm_70` での全層単一カーネル化は最悪層（GDN/MLA）のレジスタ・SMEM に全 GEMV 層が引きずられ 1 CTA/SM 化するため逆効果。一方、**CUDA 12.4–12.9 の Conditional Graph Nodes (`IF`/`WHILE`) は `sm_70` ネイティブ対応**であり、局所融合（`RMSNorm+quant`, `GDN ab+conv+seq`, `mla_q_prep+small_bmm`）との併用が最も安全かつ高速。

---

## 第 1 章: Volta (`sm_70`) 厳密マイクロアーキテクチャ & Verify (`T=6..8`) / `lm_head` 屋根線解析

### 1.1 `sm_70` 命令実行ユニットと ISA 制約マトリクス

NVIDIA Volta GV100 アーキテクチャ白書および Jia et al. (arXiv:1804.06826) の実測マイクロベンチマークに基づき、Tesla V100-PCIE-32GB（80 SMs, ブースト `1380 MHz`, HBM2 理論 `900 GB/s` / 実効 `~750 GB/s`, L2 `6 MB` / `2.155 TB/s`）の厳密な演算パイプライン性能を確定した。

| 演算パイプ / 命令 | 結果 / SM / Clk | 演算量 / SM / Clk | V100-PCIE ピーク (`1.38 GHz`) | Ridge Point (`@900` / `@750 GB/s`) | `sm_70` 固有制約 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FP32` FMA (`FFMA`)** | 64 | 128 FLOPs | 14.13 TFLOPS | 15.7 / 18.8 FLOP/B | 依存レイテンシ 4 cycles |
| **`FP16x2` (`HFMA2`)** | 128 (64 vec2) | 256 FLOPs | 28.26 TFLOPS | 31.4 / 37.7 FLOP/B | 依存レイテンシ 6 cycles |
| **`INT32` (`IADD3`/`LOP3`/`SHF`/`PRMT`/`IMAD`)** | 64 | 64 inst | 7.066 T-inst/s | — | **`IDP4A` と同一の 64 INT32 ユニットを共有** |
| **`IDP4A` (`__dp4a`)** | 64 inst | 256 MAC = 512 INT8 ops | 56.52 INT8 TOPS (7.066 T-inst/s) | 62.8 / 75.4 ops/B | FP32 とデュアル発行可だが **アンパック命令と直接競合** |
| **`HMMA.884` (`mma.sync.aligned.m8n8k4`)** | 8 TC | 512 FMA = 1024 FLOPs | **113.05 TFLOPS** (公称 112) | 124.4 / 149.3 FLOP/B | `.f32` 累算は `STEP0..3` の 4 SASS 命令 |
| **`wmma 16x16x16` (`T=8` パディング)** | N=8/16 (50%) | 512 FLOPs 実効 | 56.0 TFLOPS 実効 | 62.2 / 74.7 FLOP/B | `T=6` では 37.5%（42.0 TFLOPS）へ低下 |
| **`mma.sync.m8n8k4` (`4x1` 構成, `T=6..8`)** | **N=8 ネイティブ** | **768–1024 FLOPs 実効** | **84.0–112.0 TFLOPS 実効** | **93.3–124.4 / 112.0–149.3 FLOP/B** | **T=8 でパディング浪費 0%** |

**`sm_70` で絶対に使えない後継世代命令（Ampere/Turing/Hopper 主張の排除基準）**:
- **不在**: `IMMA`（INT8/INT4 Tensor Core: `sm_75+`/`sm_80+`）、`mma.sync.m16n8k16`（`sm_80+`）、`mma.sync.m16n8k8`（`sm_75+`）、`ldmatrix`（`sm_75+`）、`cp.async`（`sm_80+`）、ネイティブ BF16/FP8（`sm_80+`/`sm_89+`）、TMA・`wgmma`・DSMEM（`sm_90+`）。
- **ネイティブ対応**: `mma.sync.aligned.m8n8k4`（`HMMA.884`）、`lop3.b32`（`sm_50+`）、`prmt.b32`、`__dp4a`（`sm_61+`）、`__hfma2`、Cooperative Groups `grid.sync()`、CUDA VMM (`cuMemCreate`/`cuMemMap`)、CUDA 12.4–12.9 **Graph Conditional Nodes** (`CC >= 7.0`, ※ CUDA 13.0 ツールキットは `sm_70` ビルドを廃止したため、現行通り CUDA 12.8/12.9 ツールキットを維持する必要がある)。

### 1.2 量子化形式別 Arithmetic Intensity と Verify (`T=6..8`) 遅延の真因

各量子化形式の 1 重みあたりバイト数（`bpw`）と算術強度 `AI = 2 * T / bpw` [FLOP/B]：

| 量子化形式 | ブロック構造 | `bpw` | `T=1` | `T=4` | `T=6` | `T=8` | `T=16` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IQ4_XS`** (type 23) | 136 B / 256 w | 0.5313 | 3.76 | 15.06 | 22.59 | 30.12 | 60.24 |
| **`Q4_K`** (type 12) | 144 B / 256 w | 0.5625 | 3.56 | 14.22 | 21.33 | 28.44 | 56.89 |
| **`Q5_K`** (type 13) | 176 B / 256 w | 0.6875 | 2.91 | 11.64 | 17.45 | 23.27 | 46.55 |
| **`Q6_K`** (type 14) | 210 B / 256 w | 0.8203 | 2.44 | 9.75 | 14.63 | 19.50 | 39.01 |
| **`Q8_0`** (type 8) | 34 B / 32 w | 1.0625 | 1.88 | 7.53 | 11.29 | 15.06 | 30.12 |

**なぜ `native_mmvq` は `T=1` (`24.7 ms`) から `T=8` (`43.5 ms`) へ `+2.2〜2.5 ms/tok` で線形悪化するのか？**
`qsa27b_engine.cu:658` の実測校正値 `kInitVerMs[1..8] = {26.0, 29.5, 32.0, 34.5, 36.5, 38.5, 41.0, 43.5}` が示す線形増加（`+17.5 ms`）の要因は以下の 4 点の複合である：

1. **INT32 パイプライン競合**: アクティブ重み `~24.5B` に対し 1 トークンあたり `6.125B` 回の `IDP4A`（理論 `0.87 ms/tok`）が必要だが、4-bit/5-bit/6-bit ニブル展開（`LOP3`/`SHF`/`PRMT`）およびアドレス計算が **同一の 64 INT32 ユニット/SM を奪い合う**。
2. **サブブロック復元・型変換**: 32 重み（`Q4_K`/`IQ4_XS`）または 16 重み（`Q6_K`）ごとに `I2F.S32.F32`（`0.77–1.53B` 回/tok）と 2 回の `FFMA`（`1.53B` 回/tok）が発生。さらに `IQ4_XS` は非線形 16 値テーブル参照（`kvalues_iq4nl`）を要する。
3. **レジスタ圧迫による占有率低下**: `T=6..8` の累算器と `Q8_1` 活性値タイルをレジスタに保持すると SM あたりのアクティブワープ数が減り、V100 の HBM2 レイテンシ（`~800–1000 cycles`）を隠蔽できなくなり、実効演算効率が INT32/FP32 パイプの `~35–40%`（`~1.8–2.2 ms/tok`）へ低下する。
4. **コードベース固有の未チューニング箇所**: `engine/src/kernels/cuda/native_mmvq.cu:3771` にて、`T=5..8` 用の `sm_70` テーブルは **CMP 170HX (`sm_80`) 計測の `kIlRows58_80` を流用** しており（`{70, kIlRows58_80, ...}`）、`kIl1Rows` (`T=1`) と `kIlPf`（プリフェッチ版）には `sm_70` エントリ自体が存在しない。

### 1.3 `sm_70` W4A16 Verify GEMM 刷新案：`mma.sync.aligned.m8n8k4` + レジスタ直展開

現行 `qsa27b_hmma.cuh`（`k_hmma_verify_gemm`）のコード監査で判明した 5 つのボトルネック：
- (1) `wmma 16x16x16` による `T=6..8` での **50–62.5% の N 方向パディング浪費**
- (2) 毎 `K=16` サブタイル（`s=0..15`）で `d, dmin` を 16 回・`sc_v, mn_v` を 2 回 **冗長復号**（L39–52）
- (3) `s_blk`（`uint32_t`）を `uint8_t*` キャストしてバイト単位で SMEM 読み出し（バンク競合＋命令数増）
- (4) スカラ FP32 `fmaf` → `__float2half` → `s_W[4][16][16]` へ書き込み → `__syncwarp()` → `wmma::load_matrix_sync` という **毎 `K=16` での SMEM 往復**（L173–184）
- (5) `Q6_K`（type 14, `lm_head` 等）および `Q8_0`（type 8）に非対応（L212）、かつスーパーブロック間のダブルバッファリングなし。

**解決策 A: `mma.sync.aligned.m8n8k4` (`SM70_QuadPair 4x1`) + オフライン再配置 + `lop3.b32` レジスタ直展開 `[L2]`**
- **Marlin (`arXiv:2408.11743`) / BitBLAS-Ladder (`arXiv:2402.11295`, V100 `sm_70` 公式対応) の `sm_70` 適用**:
  - 上流 Marlin は `sm_80` 専用（`cp.async`, `ldmatrix`, `m16n8k16`）であり、vLLM PR #29901 の Turing 移植版も `sm_75` (`m16n8k8`) 前提。しかし **ビットインタリーブ重み配置と `lop3.b32`（`sm_50+` 対応）によるレジスタ内高速展開** は `sm_70` で完全動作する。
  - NVIDIA PTX ISA および CUTLASS CuTe (`include/cute/atom/mma_traits_sm70.hpp`, `SM70_8x8x4_F32F16F16F32_NT`) により、**`mma.sync.aligned.m8n8k4` は 1 ワープ内の 4 つの `SM70_QuadPair`**（`lanes {0..3,16..19}`, `{4..7,20..23}`, `{8..11,24..27}`, `{12..15,28..31}`）で 4 個の独立な `8x8x4` 行列積を同時実行する。
  - 4 つの QuadPair を **`4x1` 構成（`M=32, N=8, K=4`）** に配置し、全 QuadPair に同一の `4x8` 活性値タイル（`T <= 8`）を共有すれば、**`N=8` がネイティブ寸法となりパディング浪費が 0%** になる。
  - **SMEM `s_W` 往復の完全廃止**: モデルロード時にオフラインで `Q4_K`/`Q5_K`/`Q6_K` 重みを `SM70_QuadPair` 準拠の `M=32, K=4` SOA 配列へインプレース再配置（追加 VRAM 0 B）しておけば、`LDG.E.128` (`uint4`) で直接レジスタへロードし、`lop3.b32` ＋ IEEE FP16 マジックバイアス（`0x6400`）減算 ＋ `HFMA2`（`ds * q - dm`）により 4〜6 命令で `a0, a1`（`.f16x2`）フラグメントを直接生成し、`mma.sync.aligned.m8n8k4` へ投入できる（SMEM に載せるのは極小の `T=6..8` 活性値 `B` のみ）。
  - **到達可能 Roofline 予測**: `T=8` の 400 GFLOPs 積和は `HMMA.884`（実効 `84–112 TFLOPS`）なら純計算 **`~4.8 ms`** であり、`15.0 GiB / 720 GB/s ≈ 20.8 ms` の HBM2 重み転送の裏に **完全隠蔽** される。非 GEMM 固定費（GDN 漸化・QSA-MLA・Norm）`~2–4 ms` を足した Verify (`T=6..8`) の現実的到達点は **`22–26 ms`**（現行 `32.7–43.9 ms` 比で **1.4–1.8× 高速化**）。
  - **厳密性・数値精度の注意**: `Q8_1` 整数 `__dp4a` から FP16 活性値 `HMMA.884`（FP32 累算）へ移るため、現行 `native_mmvq` とビット完全一致にはならない（ただし活性値量子化誤差が消えるため数値的にはより高精度）。

- **敵対的検証による重大な除外 (`IQ4_XS` への `lop3` 適用)**:
  - `IQ4_XS`（type 23）は非線形コードブック `kQsaIq4nlTable[16] = {-127, -104, ..., 113}` を用いるため、`lop3.b32` によるアフィン変換トリックは **数学的に不成立（REJECT）**。
  - `IQ4_XS` テンソルに対しては、(a) **FLUTE (`arXiv:2407.10960`) 型ワープシャッフル／複製 SMEM LUT** を用いた展開（`__shfl_sync` LUT + `m8n8k4`、ただし LUT 命令分だけ `Q4_K` より遅い）、または (b) **`[L3]` モデル量子化時に `IQ4_XS` 層を均等 `Q4_K` へ統一**（重み増分は全層換算でも `+0.031 B/w ≈ +0.75 GiB` 未満であり、第 2 章の VRAM 回収分で吸収可能）のいずれかを選択すべきである。

- **`lm_head`（`248,320 x 5,120`, `Q6_K`, `1.043 GB`）の Roofline 限界**:
  - 純 HBM2 下限は `1.043 GB / 900 GB/s = 1.16 ms`（実効 `750 GB/s` で **`1.39 ms`**）。
  - **`T=1`（Plain / MTP-1 単発）**: 現行 `1.71 ms`（実効 `~610 GB/s`）はすでに帯域律速に近く、上限は **`~1.4–1.5 ms`**（最大 `~1.15–1.2×`、現行 `native_q6_k_pack` + `kIl1Rows_70` で接近可能）。
  - **`T=6..8`（Verify 時の全トークンロジット算出）**: `AI = 14.63–19.50 FLOP/B` に上昇し `mmvq` では `~3–4 ms` に膨らむが、`Q6_K` 対応 `m8n8k4`（`ql` 4-bit + `qh` 2-bit を `lop3.b32` 結合）を実装すれば **`~1.5–1.8 ms`** の HBM2 下限近傍に張り付かせられる。

- **即効施策 `[L1]`: V100 専用 `mmvq_il_parity` テーブル実測 (`kIlRows58_70`, `kIl1Rows_70`, `kIlPf_70`)**:
  - `docs/MMVQ_IL_TABLE.md` の手順通り `build/mmvq_il_parity --bench --emit-table --pf 0,3,4` を実機 V100 で実行し、`native_mmvq.cu:3771` の `sm_80` 流用テーブルを V100 固有値へ差し替えるだけで、完全ビット一致のまま `T=5..8` Verify と `Q6_K` `lm_head` を数%底上げできる。

---

## 第 2 章: Paged Virtual KV・MTP リングバッファ・スクラッチ共有による VRAM 解放と精度還元

### 2.1 `qsa27b_engine.cu:init()` 1M コンテキスト完全 VRAM 監査（`ctx=1,048,576, chunk=512`）

| 確保領域 (`qsa27b_engine.cu` 行番号) | 現行式・仕様 | 現行 VRAM (1M) | 改修施策 | 改修後 VRAM | 回収量 | 分類 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **モデル重み + MTP 重み** | 64L (15.00) + blk.64 (0.33) | `15.33 GiB` | 維持（インプレース再配置可） | `15.33 GiB` | `0` | — |
| **QSA-MLA `mla_c_kv`** (L872) | `16 * 1M * 216 B` (`Q4_0, R=384`) | `3.375 GiB` | *(精度投資先: `Q8_0` / `R=512`)* | — | — | — |
| **QSA-MLA `mla_k_rope`** (L873) | `16 * 4 * 1M * 68 B` (`Q8_0`) | `4.250 GiB` | 維持（Paged 化で `<1M` 節約） | `4.250 GiB` | `0` (@1M) | `[L2]` |
| **QSA-MLA `mla_k_inv_rms`** (L874) | `16 * 4 * 1M * 4 B` (`FP32`) | `0.250 GiB` | **`FP32 → FP16` 化** | `0.125 GiB` | **`+0.125 GiB`** | `[L2]` |
| **Indexer `idx_pooled`** (L876) | `16 * 262,144 * 128 * 2 B` (`FP16`) | `1.000 GiB` | **`FP16 → Q8_0` (or INT8+scale)** | `0.508–0.531 GiB` | **`+0.469–0.492 GiB`** | `[L1/L2]` |
| **Indexer `idx_k_pre`** (L875) | `16 * 4096 * 128 * 2 B` (既リング) | `0.016 GiB` | 維持 | `0.016 GiB` | `0` | — |
| **MTP KV `kc_mtp` + `vc_mtp`** (L930-931) | `4 * 1M * 272 B * 2` (`Q8_0` 1M 全確保) | **`2.125 GiB`** | **8K–16K Ring + Attention Sink 化** | `0.017–0.033 GiB` | **`+2.092–2.108 GiB`** | `[L2]` |
| **静的スクラッチ一式** (L818, L881-1018) | `idx_scores`(512M)+`gemm`(170M)+`attn_s/p`(144M)+`gdn`/`ff`/`qg`等 | **`~1.42 GiB`** | **`idx_scores` `T_tile=16` 化 (-496M) + 排他アリーナ共有** | `~0.37–0.57 GiB` | **`+0.85–1.05 GiB`** | `[L2]` |
| **GDN 状態 + CUDA コンテキスト + DFly2** | 48L `S/conv` + cuBLAS + DFly2 Q8 | `~1.00 GiB` | 維持 | `~1.00 GiB` | `0` | — |
| **合計空き VRAM (32 GiB 上限)** | 実測 `3.23 GiB` free | **`3.23 GiB` 空き** | **上記 4 点の合算** | **`~6.77–7.01 GiB` 空き** | **`+3.54–3.78 GiB`** | — |

### 2.2 4 大 VRAM 解放施策の技術詳細

1. **MTP KV の 8K–16K スライディングリング + Attention Sink 化 `[L2]`（最大効果・最優先）**:
   - `05_bench_32k_64k_1m_p5.txt` が実証した通り、`MTP (blk.64)` は FoRE 1b/2a-mtp の **1 語目ドラフト専用** であるにもかかわらず、64K 実充填時に dense スキャンが `3.90 ms` に膨れ DFly2 単体に逆転されている（1M 実充填なら **`~47–60 ms`** で完全破綻）。
   - `kc_mtp`/`vc_mtp` を「先頭 64–128 トークンの Attention Sink + 直近 8,192〜16,384 トークンのリングバッファ（`pos_slot = (p < SINK) ? p : SINK + ((p - SINK) % WIN)`）」へ変更し、RoPE は物理位置ではなく相対位置（または元位置保持）で運用することで、**`+2.10 GiB` の VRAM を回収しつつ、1M 充填時でも `mtp1` を `1.05–1.25 ms` の定数時間に封じ込める**。さらに `k_attn_prep_mtp_quant` と `k_mtp_flash_decode_part` の変更のみで実装が極めて局所的。
2. **スクラッチバッファ・アリーナ共有 + `idx_scores` タイル化 `[L2]`**:
   - 現行 `qsa27b_engine.cu:982` は `idx_scores` を `max_chunk(512) * max_blks(262,144) * 4 B = 512 MiB` で常時確保しているが、`k_qsa_v2_score_wmma` は `T_tile=16` ごとに処理するため、プリフィル時の TopK を `16` トークン単位のストリップ処理に変えるだけで `idx_scores` は **`16 MiB`（`-496 MiB`）** に激減する。
   - さらに `gemm` デクォントスクラッチ（`170 MiB`）、`attn_s_f32`/`attn_p_f16`（`144 MiB`）、`gdn_W/U/Qsc/Ksc/L`（`~120 MiB`）、`ff_g/ff_u/ff_h`（`102 MiB`）は**層内フェーズが完全排他**であるにもかかわらず個別 `cudaMalloc` されている。単一の固定オフセット・ワークスペースアリーナへ統合することで、合計 **`+0.85–1.05 GiB`** をノーリスクで回収できる。
3. **`idx_pooled` の `FP16 → Q8_0 / INT8` 量子化 `[L1/L2]` & `mla_k_inv_rms` の `FP16` 化 `[L2]`**:
   - `idx_pooled`（`16 * 262,144 * 128 * 2 B = 1.00 GiB`）を 1 ブロック 128 要素あたり `INT8[128] + FP16 scale`（`130 B/blk`, `0.508 GiB`）または `Q8_0`（`136 B/blk`, `0.531 GiB`）へ圧縮すると、**`+0.47–0.49 GiB` の VRAM 回収と同時に、1M 実充填時の `k_qsa_v2_score_decode` の HBM2 転送量が半減（`1.43 ms → 0.72–0.76 ms` @ `750 GB/s`）** する。`__dp4a` 計算コストは `T=1` でわずか `0.019 ms`（`T=8` でも `0.15 ms`）に過ぎず、純粋な速度・容量両得となる（ブロック選択再現率の検証のみ `[L1]` で実施）。
   - `mla_k_inv_rms` は正のスカラー正規化係数（ダイナミックレンジ `1e-3〜1e2`）であり、FP16（表現範囲 `6e-8〜65504`）で精度劣化なく **`+0.125 GiB`** を回収できる。
4. **Paged Virtual KV (`cuMemCreate`/`cuMemMap` + 論理→物理ブロック表) & Tree Verify Zero-Copy 化 `[L2]`**:
   - **CUDA VMM (`cuMemCreate`/`cuMemMap`) による動的スラブ成長**: `docs/VRAM_ELASTIC.md` と同様に `sm_70` でも `cuMemCreate`（物理粒度 `2 MiB`）が利用可能。`ctx < 1M`（例: 32K–256K 運用時）に未到達コンテキスト分の物理 VRAM を消費せず、`--serve` マルチセッションや別タスクへ開放できる（1M 満杯時の絶対容量削減は 0 だが、通常運用時の VRAM 余裕を劇的に高める）。
   - **ソフトウェア・ブロックテーブルによる `k_mla_kv_compact_tree` の完全撤廃**: 現行 `qsa27b_engine.cu:2466` は Tree Verify で非連続パス（Branch B）が採択された際、16 層すべてで `k_mla_kv_compact_tree<<<1, 256>>>` を起動し `mla_c_kv`/`mla_k_rope`/`mla_k_inv_rms` を物理コピーしている（`FoRE` の `commit` が `0.45–0.76 ms` と `DFly2` の `0.17 ms` より重い主因の一つ）。
   - vLLM PagedAttention (`arXiv:2309.06180`) や SGLang RadixAttention と同様に、`kQsaBlock = 4` トークン（または 16–32 トークン）単位の **論理→物理ブロックテーブル `int32_t page_table[max_blks]`** と、最大 8 個の投機ノード用一時スロットを導入すれば、採択時は **`page_table` のポインタ差し替えのみ（Zero-Copy）** で完了し、`k_mla_kv_compact_tree` を完全削除できる（`k_qsa_mla_decode_splitk_wmma` 側は既に `top_blocks` による間接参照 `sh_pos[tid]` を持っているため、カーネル内オーバーヘッドは実質 0！）。

### 2.3 回収 VRAM (`~6.88 GiB` 空き @ 1M) の精度アップグレード投資試算

| 精度アップグレード案 | 追加 VRAM (@1M) | 残余 VRAM (@1M) | 速度影響（改修後） | 分類 | 判定 |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **案 1: `mla_c_kv` `Q4_0 → Q8_0` (`avg_rank=384`)** | **`+3.000 GiB`** | **`~3.88 GiB`** | `+0.17 ms` 級（L2 ヒット＋80 SM 飽和時ほぼ誤差） | `[L2]`（コード既対応 `--mla-kv-q8` ＋ VRAM 解放で 1M 解放） | **最優先 PASS** |
| **案 2: `mla_rank` `384 → 512` (`Q4_0`)** | `+1.125 GiB` | `~5.75 GiB` | SMEM 改修後なら微小増 | `[L3]`（MLA 再蒸留/SVD 要） | **PASS** |
| **案 3: `mla_c_kv Q8_0` + `mla_rank 512` 両取り** | **`+5.125 GiB`** | **`~1.75 GiB`** | スクラッチ上限厳守＋`K_TILE=128` 必須 | `[L2]+[L3]` | **条件付き PASS** |
| **案 4: `kQsaTopBlocks` `512 → 1024`（4096 tok 選択）** | `~+0.004 GiB` | `~6.88 GiB` | 16 層計 `+21.25 MiB` 読込 = **`+0.03–0.15 ms`**（80 SM 飽和時） | `[L0/L2]` | **高 ROI PASS** |

---

## 第 3 章: Async PCIe 3.0 Host-RAM オフロード & 厳密再スコアリングの敵対的検証

### 3.1 2024–2026 長文オフロード・スパース取得研究の整理

- **ShadowKV** (ICML 2025, `arXiv:2410.21465`): 低ランク Pre-RoPE Key を GPU に常駐させ、Value キャッシュを CPU RAM へオフロード。Post-RoPE 類似度で重要チャンク（`C=8`）を選択し、CUDA マルチストリームで PCIe 転送と GPU Key 復元をオーバーラップ（A100 PCIe 4.0 環境で 3.04× スループット）。
- **InfiniGen** (OSDI 2024, `arXiv:2406.19707`) / **DoubleSparse** (`arXiv:2408.07092`): 前層の活性値から次層の重要トークンを投機予測し、層を跨いで PCIe プリフェッチを実行。
- **Quest** (ICML 2024, `arXiv:2406.10774`): ページ単位の Key min/max 境界を GPU に保持しクエリ依存でページを絞り込む。
- **MagicPIG** (ICLR 2025, `arXiv:2410.16179`) / **NEO** (MLSys 2025, `arXiv:2411.01142`) / **RetroInfer** (`arXiv:2505.02922`) / **KTransformers** (SOSP 2025): 遅い PCIe 越しに巨大 KV を運ぶ代わりに、CPU RAM 側で LSH サンプリングや並列 Attention 計算自体を実行し、結果（小ベクトル＋LSE）だけを GPU へ返す非対称ハイブリッド方式。

### 3.2 敵対的 PCIe 3.0 x16 (`12.0 GB/s`) Roofline 監査

V100-PCIE の PCIe 3.0 x16 実効 Pinned DMA 帯域は **H2D `~12.0 GB/s` / D2H `~12.5 GB/s`**（理論 15.75 GB/s）、小パケット DMA 起動・完了オーバーヘッドは **`~3–5 µs/call`** である。

#### 検証ケース A: ShadowKV 型スパース KV 取得（`512 blocks × 4 tok = 2,048 tok/層 × 16 QSA 層`）

| 取得対象 (`2,048 tok/層`) | 1 層転送量 | 16 層合計/step | 連続 H2D 時間 (`@12 GB/s`) | 512 散在ブロック個別 DMA (`8,192` 回 × `3–5 µs`) |
| :--- | :---: | :---: | :---: | :---: |
| **`FP16 c_kv` (`R=512`, `1024 B/tok`)** | `2.00 MiB` | `32.00 MiB` | `0.175 ms/L` (`2.80 ms/step`) | **`24.6–41.0 ms/step`** |
| **`FP16 c_kv` (`R=384`, `768 B/tok`)** | `1.50 MiB` | `24.00 MiB` | `0.131 ms/L` (`2.10 ms/step`) | **`24.6–41.0 ms/step`** |
| **`Q8_0 c_kv` (`R=512`, `544 B/tok`)** | `1.06 MiB` | `17.00 MiB` | `0.093 ms/L` (`1.49 ms/step`) | **`24.6–41.0 ms/step`** |
| **`Q8_0 c_kv` (`R=384`, `408 B/tok`)** | `0.80 MiB` | `12.75 MiB` | `0.070 ms/L` (`1.11 ms/step`) | **`24.6–41.0 ms/step`** |

**なぜ「1 層 `0.175 ms` だから 3 層 GDN（`1.2–1.6 ms`）の裏に隠せる」という直感は崩壊するのか？（3 つの決定的反証）**
1. **因果依存の壁（Fatal Causal Wall）**: QSA 層 `L` で必要な `top_blocks[L]` は、層 `L` の入力隠れ状態 `h_L` から計算される（`W_idx_q * h_L` と `idx_pooled[L]` の内積）。`h_L` は直前の **3 層目 GDN（層 `L-1`）が完了するまで存在しない**。したがって 3 層 GDN の計算中に `top_blocks[L]` を知ることは不可能であり、層 `L` 内で `top_blocks[L]` 確定後に残る並列計算窓は `q_proj` 程度の **`<0.05 ms`** しかなく、転送時間を隠蔽できない。前トークン `top_blocks[t-1]` の投機プリフェッチを行っても 10–30%（50–150 ブロック/層）のミスが必ず発生し、同期ストールか精度劣化を招く。
2. **Scatter-Gather / CPU ギャザー遅延**: 512 個の非連続 `2–4 KiB` ブロックを個別 DMA 発行すれば **`24.6–41.0 ms/step`** で即死する。CPU 側で Pinned 連続バッファへコピーしてから 1 本の DMA にまとめても、1 層あたり 512 回のランダム DRAM LLC/TLB ミス（`0.10–0.25 ms/L` = `1.6–4.0 ms/step`）＋ 連続 H2D（`1.49–2.80 ms/step`）で合計 **`3.5–7.0 ms/step` の隠蔽不能なストール** となる。
3. **決定打（HBM2 内に 100% 収まる）**: 第 2 章の通り、`ctx <= 1M` では VRAM 回収により **`Q8_0` `c_kv` 自体が 100% V100 HBM2 内に常駐可能** であり、HBM2 からの 16 層読み込みはわずか **`~0.35 ms/step`**（PCIe 案より **10–20× 高速**）で完結する。

#### 検証ケース B & C の判定

- **MTP KV (`2.125 GiB`) の PCIe オフロード**: `2.125 GiB / 12.0 GB/s = 190.1 ms/step`（現行デコードの 7.7× 遅延）→ **完全 REJECT**（8K–16K VRAM リングで代替）。
- **Host RAM 厳密 FP16 KV + VRAM `Q4_0` による CPU 側ハイブリッド再スコアリング (`NEO`/`MagicPIG` 型)**: `ctx <= 1M` では純 VRAM `Q8_0`（`~0.35 ms/step`）が CPU AVX2 計算（`~1.5–2.5 ms/step`）を精度・速度ともに圧倒するため **REJECT**。
- **例外的な適用領域（`[L2]` 条件付き PASS）**: 将来 **`ctx = 2M〜4M`** へ拡張し HBM2 32 GiB を物理超過する場合に限り、「直近・高頻度の Hot ページ + `idx_pooled (Q8_0)` を VRAM 常駐、Cold ページを Host RAM へ退避し、**Cold ヒット分のみ CPU 側で並列 Attention を計算し GPU の Hot 出力と LSE マージする `NEO`/`MagicPIG` 型ハイブリッド**（PCIe 転送量は `24 * 512 * 2 B = 24 KiB/層` のみ、DMA 遅延極小！）」が唯一の合理的設計となる。

---

## 第 4 章: カーネル融合・FlashMLA SMEM 最適化・TopK 並列化・CUDA Graphs vs Megakernel

### 4.1 `k_qsa_mla_decode_splitk_wmma` の 96 KiB SMEM 崖突破 & 80 SM 飽和設計 `[L2]`

`qsa27b_kernels.cuh:3784-4143` の精密コード監査により、現行の動的 SMEM 使用量は以下の正確な一次式に従うことが判明した：

$$\text{SMEM}(R) = 36,288\text{ B} + 112 \cdot R\text{ B}$$

- `R=256`: `64,960 B` (`63.44 KiB`) → **1 CTA/SM**
- `R=384`: `79,296 B` (`77.44 KiB`) → **1 CTA/SM**
- `R=512`: **`93,632 B` (`91.44 KiB`)** → V100 上限 `98,304 B` (`96 KiB`) ギリギリ、**1 CTA/SM（256 thr / 2048 thr = 12.5% 占有率）**

**敵対的検証で見抜いた落とし穴と完全解決策**:
- **落とし穴**: 単純に `sh_q_lat`/`sh_c` を `K_TILE=128` へ分割するだけでは `36,288 + 14,336 = 50,624 B > 49,152 B (48 KiB)` となり、**依然として 1 CTA/SM のまま改善しない**。
- **解決策（ゼロ・オーバーヘッド SMEM エイリアシング + `K_TILE=128`）**:
  - 現行コード（L3863–3872, L4026, L4060）を精査すると、`sh_kr`（`4 * 32 * 72 * 2 B = 18,432 B`）は RoPE `QK^T` 終了後に前半 `9,216 B` のみが `sh_s_rope`（`4 * 16 * 36 * 4 B`）として再利用され、**後半 `9,216 B` は完全未使用のまま放置されている**。
  - `sh_s0 + sh_s1` の合計はちょうど **`2 * 32 * 36 * 4 B = 9,216 B`** であり、`sh_kr` の未使用後半領域へ **1 バイトの過不足なく完全エイリアシング可能**！さらに `sh_p`（`1,920 B`）も softmax 後に `sh_s0` 領域へ重ねられる。
  - これにより固定部が `36,288 → 25,152 B`（`sh_p` 重ねなしでも `27,072 B`）へ縮小し、**`K_TILE=128` タイル化と合わせて SMEM = `39,488–41,408 B`（`<= 48 KiB`）を達成 → 2 CTAs/SM（占有率 2×）** を `R=256/384/512` すべてで実現できる！
  - なお `K_TILE=128` による `c_kv` の 2 パス参照（`QK^T` と `PV`）は、1 層あたり `2,048 tok * 544 B (Q8_0, R=512) = 1.06 MiB` であり V100 の **`6 MB` L2 キャッシュ（`2.155 TB/s`）に 5.6× 余裕で収まる**ため HBM2 再読込は発生しない。
- **Grid 並列化とベクトル化ロードの同時改修**:
  - 現行 `kMlaDecSplits = 32` は `T=1` で 32 CTA しか起動せず **80 SM の 60% が遊休**、`T=6` でも `192 CTA = 2.4 waves` で 3rd wave の tail effect が大きい。`T` に応じて `splits = 80` (`T=1`) / `40` (`T=2`) / `27` (`T=3`) / `20` (`T=4`) / `16` (`T=5..8`)（計 `80〜160 CTAs`、2 CTAs/SM で完全整数 wave 化）へ動的調整（CUDA Graph 別に静的固定可）することで全 80 SM を飽和させる。
  - L3974–4000 の **1 バイト単位 `__ldg` ロード** を `uint4` / `uint2` ベクトル化ロード + `__hfma2` デクォントへ置き換えることで、メモリ命令発行数を 4–8× 削減する。

### 4.2 1M 実充填時の暗黒ボトルネック：`k_qsa_v2_select_topk` の解体 `[L2]`

`qsa27b_kernels.cuh:1205-1360` のコード監査で発見した重大ボトルネック：
- 現行 `k_qsa_v2_select_topk<<<T, 512>>>` は **`T` 個の CTA（`T=1` で 1 CTA、`T=6` で 6 CTA = 92.5% の SM が遊休！）** のみで、`scores[t, 0..262143]`（1 MiB）に対し 3 回の Radix ヒストグラム走査＋1 回の出力走査の **計 4 パス（4 MiB/tok/層）** を行う。単一 SM の実効帯域（~12 GB/s）に縛られ、1M 実充填時には 16 層計 **`~5.3 ms/step`**（`T=6` で `idx_scores` 走査競合込みさらに増大）に膨らむ。
- **改修案（`Score + Pass-0 ヒストグラム融合` ＋ マルチ CTA 並列フィルタ `[L2]`）**:
  - すでに 160 CTA で `idx_pooled` を走査している `k_qsa_v2_score_decode` 内で、各ブロックのスコア上位 11-bit (`ord >> 21`) を **SMEM 局所ヒストグラム集計 → 終了時 L2 グローバル `atomicAdd`** することで、Pass-0（最大コストの 262K 走査）を完全消滅させる。
  - さらに残るしきい値絞り込み・抽出を 16–32 CTA/tok の Split-K 並列スキャンへ変更することで、1M 充填時の TopK 遅延を **`~5.3 ms → <0.5 ms`** へ 10× 削減する。

### 4.3 Persistent Megakernel (MPK) vs CUDA Graphs + Conditional Nodes + 局所融合

| 比較軸 | 全層単一 Persistent Megakernel (`grid.sync()`, MPK 型) | CUDA Graphs + Conditional Nodes + 局所ターゲット融合 |
| :--- | :--- | :--- |
| **参照研究と `sm_70` 制約** | MPK (OSDI 2026, `arXiv:2512.22219`), HazyResearch "No Bubbles" (2025) は **Hopper `sm_90` TMA + `wgmma` + DSMEM** 前提。`sm_70` には非同期コピーも DSMEM もない。 | **CUDA 12.4–12.9 Conditional Graph Nodes (`IF`/`WHILE`/`SWITCH`) は `CC >= 7.0` (`sm_70`) でネイティブ動作**。現行 `qsa27b_engine.cu` はすでに `graph_dec`/`graph_ver`/`graph_ver_tree` を具備。 |
| **レジスタ / SMEM 結合リスク** | **致命的**: 64 層異種演算（GDN・QSA-MLA・SwiGLU・GEMV）を 1 カーネルに閉じ込めると、最悪層（128–255 regs/thr, >48 KiB SMEM）に引っ張られ **全 GEMV 層が 1 CTA/SM へ転落** し、HBM2 レイテンシ隠蔽が崩壊。 | **完全分離**: 各カーネルが最適占有率（GEMV は 4–8 CTAs/SM、改修 FlashMLA は 2 CTAs/SM）を維持可能。 |
| **バリア / 起動遅延 (`600–800` ops)** | `grid.sync()` × 600–800 回 (`~1.0–2.5 µs`/回) = **`0.6–2.0 ms/step`**（改善せず）。 | 現行 CUDA Graph ギャップ (`~1.5–2.5 µs`) = `0.9–1.5 ms/step` → 局所融合でカーネル数を半減（`~300`）すれば **`~0.4–0.8 ms/step`**。 |
| **`sm_70` 判定** | **REJECT**（全層統合は逆効果；単一演算内の永続グリッド化のみ許容） | **PASS**（本命アーキテクチャ） |

**高 ROI 局所ターゲット融合リスト `[L2]`（占有率非破壊・`IKISUGI-phase0` 適用箇所）**:
1. **Fused `k_add_rms` + `native_quantize_q8_1` / `k_to_f16`**（`qsa27b_engine.cu:1258, 1635`）: 全 64 層 × 2 回 = **128 回のカーネル起動＋`h` の HBM 往復**を削減（`~0.3–0.5 ms` 短縮）。
2. **Fused `k_gdn_ab` + `k_conv_seq` + `k_gdn_seq`（または `k_gdn_tree_verify`）**（`qsa27b_engine.cu:1276-1315`）: 48 GDN 層で `hc`/`alpha`/`beta` の HBM 中間書き戻しと **96 回の起動ギャップ** を削減。
3. **Fused `k_mla_q_prep` + `k_mla_small_bmm` (`q_lat` 吸収)** & **`k_mla_small_bmm` (`w_vb`) + `k_mla_v_gate_unpack`**（`qsa27b_engine.cu:1344, 1485, 1574, 1586`）: 16 QSA 層 × 2 = 32 回起動と `mla_q_nope_f16`/`mla_ctx_f32` 中間 HBM トラフィックを削減。
4. **CUDA 12.x Graph Conditional Nodes (`IF`/`WHILE`) による FoRE / Adaptive Speculation 制御統合**: 現行 6 種の個別グラフ（`graph_dec`, `graph_ver`, `graph_ver_tree` × short/long）とホスト側分岐・`D2H` 同期（`ver_n_sel` コピー等）を統合し、CPU-GPU 同期泡を削減。

---

## 第 5 章: 全技術 統合比較表（`L0/L1/L2/L3` 分類・`sm_70` 判定・`IKISUGI-phase0` 改修ターゲット）

| # | 技術 / 施策 | 分類 | `sm_70` 判定 | VRAM 影響 (@1M) | 速度影響 (V100) | 精度 / 機能への寄与 | `IKISUGI-phase0` 改修対象ファイル |
| :-: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **1** | **MTP KV 8K–16K Ring + Attention Sink** | `[L2]` | **PASS** | **`+2.10 GiB` 回収** | `mtp1` @1M: **`~50ms → 1.1ms`** (64K: `3.9 → 1.1ms`) | 解放 VRAM を `c_kv Q8_0` へ投資可；長文でも FoRE 1b を常時維持 | `qsa27b_engine.cu` (L930-931), `qsa27b_kernels.cuh` (L2391-2562) |
| **2** | **スクラッチアリーナ共有 + `idx_scores` タイル化 (`T_tile=16`)** | `[L2]` | **PASS** | **`+0.85–1.05 GiB` 回収** | プリフィル L2 局所性微増 | 精度劣化ゼロで VRAM 余裕を確保 | `qsa27b_engine.cu` (L816-1018, L1440-1452) |
| **3** | **`idx_pooled` `FP16 → Q8_0/INT8` 圧縮 & `mla_k_inv_rms` `FP16` 化** | `[L1/L2]` | **PASS** | **`+0.59–0.62 GiB` 回収** | 1M Indexer HBM 半減 (**`-0.7 ms`**) | TopK 再現率キャリブ検証 (`[L1]`) 後、解放 VRAM を `c_kv` へ投資 | `qsa27b_engine.cu` (L874-876), `qsa27b_kernels.cuh` (L929-1196, L3095-4010) |
| **4** | **`mla_c_kv` `Q4_0 → Q8_0` 常時有効化 (`avg_rank=384`)** | `[L2]` *(既フラグ解放)* | **PASS** | `-3.00 GiB` (残 `3.88 GiB`) | `+0.1〜0.2 ms` 未満 | **1M 長文精度・NIAH・推論一貫性を大幅向上** | `qsa27b_engine.cu` (L695, `--mla-kv-q8` 既実装) |
| **5** | **`kQsaTopBlocks` `512 → 1024`（2048 → 4096 tok 参照）** | `[L0/L2]` | **PASS** | `~0 GiB` (`+4 MiB`) | `+0.03–0.15 ms` (施策 8 併用時) | **スパースアテンション再現率の大幅改善** | `qsa27b_kernels.cuh` (L18), `qsa27b_engine.cu` (L907-908, L983) |
| **6** | **`mma.sync.aligned.m8n8k4` (`4x1, N=8`) + `lop3.b32` レジスタ直展開 (`Q4_K`/`Q5_K`/`Q6_K`)** | `[L2]` | **PASS** | `0 GiB` (インプレース再配置) | Verify (`T=6..8`): **`33–44 ms → 22–26 ms`** (**1.4–1.8×**); `lm_head(T=8)`: `3–4 → 1.6 ms` | 大型ツリー (`len_a+len_b=8`, FoRE 2a) の実効速度を大幅押し上げ | `qsa27b_hmma.cuh` (全面刷新), `qsa27b_engine.cu` (L325-362, L1198-1222) |
| **7** | **`IQ4_XS` への `lop3.b32` アフィン直展開** | `[L2]` | **REJECT** | — | — | 非線形 LUT (`kQsaIq4nlTable`) のため数学的不成立。FLUTE 型 LUT 展開か `[L3]` `Q4_K` 統一が必要 | `qsa27b_hmma.cuh` (L100-118) |
| **8** | **`k_qsa_mla_decode_splitk_wmma` SMEM エイリアシング (`<=48 KiB`) + 80–160 CTA 飽和 + `uint4` ロード** | `[L2]` | **PASS** | `0 GiB` | `mla_attn` 占有率 2× (12.5→25%)・`T=1` SM 遊休 60→0%・`R=512` 崖回避 | `top1024`・`Q8_0`・`R=512` 化しても高速性を維持 | `qsa27b_kernels.cuh` (L30, L3783-4295) |
| **9** | **`k_qsa_v2_select_topk` の Score 融合 Pass-0 + Split-K 並列化** | `[L2]` | **PASS** | `~+2 MiB` | 1M 充填時 TopK: **`~5.3 ms → <0.5 ms`** (**~10×**) | 1M 実充填時のデコード劣化防止 | `qsa27b_kernels.cuh` (L1151-1360) |
| **10** | **V100 実測 `mmvq_il_parity` テーブル (`kIlRows58_70`, `kIl1Rows_70`, `kIlPf_70`)** | `[L1]` | **PASS** | `0 GiB` | Verify `T=5..8`・`T=1` `lm_head` を **3–8%** 即効改善 | ビット完全一致保証 | `engine/src/kernels/cuda/native_mmvq.cu` (L3657-3825) |
| **11** | **Paged Virtual KV (`cuMemCreate` 2 MiB スラブ + 論理ブロック表) & Tree Zero-Copy** | `[L2]` | **PASS** | `<1M` 時に数 GiB 動的解放 | `commit` から `k_mla_kv_compact_tree` 除去 (`-0.2〜0.4 ms`) | Branch B 採択コスト削減・マルチセッション効率化 | `qsa27b_engine.cu` (L860-905, L2465-2476), `qsa27b_kernels.cuh` (L3218, L3939) |
| **12** | **局所カーネル融合 (`RMSNorm+quant`, `GDN`, `MLA prep+bmm`) + CUDA 12.x Conditional Graph Nodes** | `[L2]` | **PASS** | `0 GiB` | 起動数 600→300、HBM 往復削減 (**`-0.8〜1.5 ms/step`**) | 全モード（Plain/DFly2/FoRE）の底上げ | `qsa27b_kernels.cuh` (L90-185, L2852-2955), `qsa27b_engine.cu` (L1251-1688) |
| **13** | **`mla_rank` `384 → 512` 統一 & `IQ4_XS → Q4_K` 量子化統一** | `[L3]` | **条件付き PASS** | `Q8_0+R512`: `-5.125 GiB` (残 `1.75 GiB`); `Q4_K` 統一: `-0.7 GiB` | `m8n8k4` 適用率 100% 化で Verify さらに高速化 | **KV 表現力 (`R=512`) と量子化精度の同時向上** | モデル再蒸留・GGUF 再量子化パイプライン |
| **14** | **ShadowKV 型 PCIe 3.0 スパース KV 取得 (`ctx <= 1M`)** | `[L2]` | **REJECT** | VRAM 減だが不要 | **`+3.5–7.0 ms/step`** 悪化（因果依存で隠蔽不可＋Scatter-Gather 遅延） | `ctx <= 1M` では純 VRAM `Q8_0` に完敗（`2M–4M` 拡張時のみ `NEO` 型 CPU Attention を検討） | — |
| **15** | **MTP KV の PCIe 3.0 オフロード** | `[L2]` | **REJECT** | `+2.125 GiB` | **`+190.1 ms/step`**（完全破綻） | 施策 1（VRAM Ring）が全指標で圧勝 | — |
| **16** | **全層単一 Persistent Megakernel (`grid.sync()`, MPK 型)** | `[L2]` | **REJECT** | `0 GiB` | 占有率 1 CTA/SM 固定化で **大幅悪化リスク** | `sm_70`（TMA/cp.async/DSMEM 不在）では CUDA Graphs + 局所融合が優位 | — |

---

## 第 6 章: 推奨実装ロードマップ（V100 32GB 最適化順序）

### Phase 1（即効・低リスク：1M `c_kv Q8_0` 解放 & `64K+` FoRE 復活）
1. **`[L1]`** `mmvq_il_parity --bench --emit-table --pf 0,3,4` を実機 V100 で計測し、`native_mmvq.cu` へ `kIlRows58_70` / `kIl1Rows_70` / `kIlPf_70` を登録。
2. **`[L2]`** `kc_mtp`/`vc_mtp` を **8K–16K Sliding-Window Ring + Attention Sink (64–128 tok)** へ改修（`+2.10 GiB` 回収、64K/1M での `mtp1` を `~1.1 ms` へ固定）。
3. **`[L2]`** `idx_scores` を `T_tile=16` ストリップ化（`-496 MiB`）＋排他スクラッチアリーナ共有（計 `+0.85–1.05 GiB` 回収）＋`mla_k_inv_rms` FP16 化（`+0.125 GiB`）。
4. **`[L2]`** 上記により **`~6.4 GiB` 空き VRAM @ 1M** を確保し、**`--mla-kv-q8` (`c_kv Q8_0`) を 1M 標準構成へ格上げ**（残余 `~3.4 GiB`）。

### Phase 2（中規模カーネル改修：Verify `1.5×` 高速化 & 1M 実充填対応）
5. **`[L2]`** `qsa27b_hmma.cuh` を **`mma.sync.aligned.m8n8k4` (`SM70_QuadPair 4x1, M=32, N=8, K=4`) + オフライン SOA 再配置 + `lop3.b32` レジスタ直展開** へ全面刷新（`Q4_K`/`Q5_K`/`Q6_K` 対応、`s_W` SMEM 往復撤廃）。Verify `T=6..8` を `33–44 ms → 22–26 ms`、Verify `lm_head` を `~1.6 ms` へ短縮。
6. **`[L2]`** `k_qsa_mla_decode_splitk_wmma` の `sh_s0+sh_s1` ↔ `sh_kr` 後半エイリアシング＋`K_TILE=128` により SMEM を **`<= 41.4 KiB`（2 CTAs/SM）** へ削減、`splits` 動的最適化（80–160 CTAs）＋`uint4` ロード実装。同時に **`kQsaTopBlocks` `512 → 1024`**（`[L0/L2]`）を有効化し長文検索精度を引き上げ。
7. **`[L1/L2]`** `idx_pooled` の `Q8_0/INT8` 圧縮（`+0.48 GiB`, Indexer HBM 半減）＋`k_qsa_v2_score_decode` への Pass-0 ヒストグラム融合・Split-K TopK 並列化（1M 充填時 TopK `5.3 → <0.5 ms`）。

### Phase 3（システム成熟 & モデル連携：`[L2]` / `[L3]`）
8. **`[L2]`** 論理→物理ブロックテーブル導入による `k_mla_kv_compact_tree` 撤廃（Zero-Copy Tree Verify）＋`cuMemCreate`/`cuMemMap` 動的スラブ確保。
9. **`[L2]`** `k_add_rms + quantize`・`GDN`・`MLA prep+bmm` の局所カーネル融合と、CUDA 12.8/12.9 **Conditional Graph Nodes (`IF`/`WHILE`)** による FoRE 分岐のデバイス完結化。
10. **`[L3]`** 必要に応じ `mla_rank 384 → 512` 統一および `IQ4_XS → Q4_K` 均等化を実施（回収済み VRAM により `Q8_0 + R=512` の 1M 常駐と全層 `m8n8k4` 100% 適用を両立）。

---

## 検証済み参考文献・一次資料一覧

### ハードウェア・PTX ISA・CUTLASS 一次資料
1. NVIDIA Volta GV100 Architecture Whitepaper: https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf
2. Zhe Jia, Marco Maggioni, Benjamin Staiger, Daniele P. Scarpazza (Citadel), *"Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking"*, arXiv:1804.06826 (2018): https://arxiv.org/abs/1804.06826
3. NVIDIA PTX ISA — Warp-Level Matrix Instructions (`mma.sync.aligned.m8n8k4`): https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma
4. NVIDIA CUTLASS CuTe `SM70_8x8x4` / `SM70_QuadPair` Traits: https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm70.hpp
5. NVIDIA CUDA C++ Programming Guide (Arithmetic Throughput, CUDA Graphs Conditional Nodes, Virtual Memory Management `cuMemCreate`): https://docs.nvidia.com/cuda/cuda-c-programming-guide/

### 量子化 GEMM・デクォントカーネル (2024–2026)
6. Elias Frantar et al., *"MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models"*, arXiv:2408.11743 (2024): https://arxiv.org/abs/2408.11743 | https://github.com/IST-DASLab/marlin
7. Lei Wang et al. (Microsoft Research), *"Ladder: Enabling Efficient Low-Precision Deep Learning Computing through Hardware-aware Tensor Transformation"* (BitBLAS), USENIX OSDI 2024, arXiv:2402.11295: https://arxiv.org/abs/2402.11295 | https://www.usenix.org/conference/osdi24/presentation/wang-lei | https://github.com/microsoft/BitBLAS/tree/osdi24_ladder_artifact
8. Gunho Park et al., *"LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models"*, ICLR 2024, arXiv:2206.09557: https://arxiv.org/abs/2206.09557
9. Han Guo et al. (MIT / CMU), *"FLUTE: Fast Matrix Multiplications for Lookup Table-Quantized LLMs"*, EMNLP 2024, arXiv:2407.10960: https://arxiv.org/abs/2407.10960
10. Yujun Lin et al. (MIT Han Lab), *"QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving"*, MLSys 2025, arXiv:2405.04532: https://arxiv.org/abs/2405.04532
11. Yilong Zhao et al., *"Atom: Low-bit Quantization for Efficient and Accurate LLM Serving"*, MLSys 2024, arXiv:2310.19102: https://arxiv.org/abs/2310.19102
12. `llama.cpp` GGML Quantization Formats & `ggml-cuda` Volta (`sm_70`) kernels: https://github.com/ggerganov/llama.cpp/blob/master/ggml/src/ggml-common.h

### Paged KV・MLA・Speculative Tree・CPU-GPU オフロード (2023–2026)
13. Woosuk Kwon et al., *"Efficient Memory Management for Large Language Model Serving with PagedAttention"* (vLLM), SOSP 2023, arXiv:2309.06180: https://arxiv.org/abs/2309.06180
14. Zihao Ye et al., *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"*, MLSys 2025 (Best Paper), arXiv:2501.01005: https://arxiv.org/abs/2501.01005
15. DeepSeek-AI, *FlashMLA* (2025): https://github.com/deepseek-ai/FlashMLA
16. Hanshi Sun et al., *"ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference"*, ICML 2025, arXiv:2410.21465: https://arxiv.org/abs/2410.21465
17. Wonbeom Lee et al., *"InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management"*, OSDI 2024, arXiv:2406.19707: https://arxiv.org/abs/2406.19707
18. Jiaming Tang et al., *"Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference"*, ICML 2024, arXiv:2406.10774: https://arxiv.org/abs/2406.10774
19. Zhuoming Chen et al., *"MagicPIG: LSH Sampling for Efficient LLM Generation"*, ICLR 2025, arXiv:2410.16179: https://arxiv.org/abs/2410.16179
20. Yaoqi Chen et al. (Microsoft Research), *"RetroInfer: A Vector Storage Engine for Scalable Long-Context LLM Inference"*, arXiv:2505.02922 (2025): https://arxiv.org/abs/2505.02922
21. Shuo Yang et al., *"Post-Training Sparse Attention with Double Sparsity"* (DoubleSparse), arXiv:2408.07092 (2024): https://arxiv.org/abs/2408.07092
22. Xuanlin Jiang et al., *"NEO: Saving GPU Memory Crisis with CPU Offloading for Online LLM Inference"*, MLSys 2025, arXiv:2411.01142: https://arxiv.org/abs/2411.01142
23. Hongtao Chen et al. (Tsinghua MADSys), *"KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models"*, SOSP 2025: https://github.com/kvcache-ai/ktransformers | https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
24. Ying Sheng et al., *"FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU"*, ICML 2023, arXiv:2303.06865: https://arxiv.org/abs/2303.06865
25. Yuhui Li et al., *"EAGLE-2"* (EMNLP 2024, arXiv:2406.16858): https://arxiv.org/abs/2406.16858 | *"EAGLE-3"* (2025, arXiv:2503.01840): https://arxiv.org/abs/2503.01840 | Zhuoming Chen et al., *"Sequoia"* (NeurIPS 2024, arXiv:2402.12374): https://arxiv.org/abs/2402.12374

### Persistent Megakernel・Flash-Decoding・CUDA Graphs (2023–2026)
26. Xinhao Cheng et al., *"MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs"* (Mirage Persistent Kernel), OSDI 2026, arXiv:2512.22219: https://arxiv.org/abs/2512.22219 | https://github.com/mirage-project/mirage
27. Benjamin Spector et al. (Stanford Hazy Research), *"Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B"* (May 2025): https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
28. Tri Dao et al. (Stanford CRFM), *"Flash-Decoding for long-context inference"* (Oct 2023): https://crfm.stanford.edu

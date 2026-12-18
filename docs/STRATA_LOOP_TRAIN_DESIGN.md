# `strata-loop-train`: PyTorch 非使用 ネイティブ CUDA `EC-MLA` + `Stop-Guard` 適応学習設計書 (Rev 4)

> **関連設計・実測ログ**: [LOOPED_MLA_QSA_DESIGN_REVIEW.md](LOOPED_MLA_QSA_DESIGN_REVIEW.md) 第 9〜12 章
>
> **前提コミット**: `feat/qsa27b-looped-v31` (`be0111c`, `a2e3f9a`)
>
> **絶対原則**: PyTorch は評価・学習の全工程で一切使用しない。学習時の前方計算は [`strata-qsa27b`](../engine/src/qsa27b/qsa27b_engine.cu) の `--chunk 512` `SCORE` 経路と同一の CUDA カーネル（`Q4_0` / `Q8_0` / `FP16`・Exact KNorm・QSA Top-512 疎選択 / `kMaxAllBlocksL(2052)` Dense TC・Weight Absorption・`Option 2P-Mixed`・`B-kr`）を使用し、**`--chunk 512` の `SCORE` 経路と同一 GPU 上でビット一致する $G_0 = 0$** を保証する（※同一モデルでも GPU 0 vs GPU 1 間の FP16 丸め床は `FKL = 4.43e-4`、また **`n_tok = 1` デコード時** は `MMVQ Q8_1` / `k_gdn_seq` / Split-K 別経路を通るため、デコードパリティは Gate T2 で別途確認する）。

---

## 1. 背景と完了ゲート（Exit Criteria）

### 1.1 Step 0b（Section 10 / 11）で確定した現状ベースライン

`Option 2P-Mixed`（[`be0111c`](../engine/src/qsa27b/qsa27b_engine.cu)）＋ `B-kr` 厳密 LoRA 移植により、推論側は以下を達成・検証済みである。

- **1M コンテキスト VRAM 余剰（V100-PCIE-32GB）**: `--max-context 1048576 --chunk 512 --mla-2p-gen 65536 --mla-2p-mixed --loop-b-kr` において、`T=3` で KV `8.35 GiB` / 推論後空き `5,405 MiB`（`5.28 GiB`）、`T=2` で KV `8.11 GiB` / 空き `5,733 MiB`（`5.60 GiB`）。
- **G3 パリティ**: `Q4_0/Q8_0` (`G3-A`)・`Q8_0/FP16` (`G3-B`) の 4 文書（全 `eval_start % 4`）で `FKL = 0.000e+00`, `Top-1 = 100.00%`, `L39 max rel_l2 = 0.000e+00`, CUDA Graph ON 64 トークン生成完全一致、`G3-C` 3 ターン `--serve` resume 完全一致。
- **DFly2 スモーク**: `28.30 tok/s`, `mean_tau = 2.000` (`acc = 13/22`), post-dfly2 空き `11.73 GiB`。
- **Step 0b 参考ベースライン（`--max-context 16384 --chunk 1024`, `val_final` 24 件 / 28,379 評価トークン, 教師 = 非圧縮 `QSA-GQA Skip ω=0`）**:
  - `C9` (`T=3 1P Q4/Q8`): `ALL FKL = 0.0349`, `8–16K = 0.0596` (`Top-1 84.38%`), Reasoning 全行平均 `Δlogp(</think>) = +0.8544` (`|Δ|=0.9802`), `L39 rel_l2 = 0.1596 / 0.1497 / 0.1590`。
  - `C10` (`T=3 1P Q8/FP16`): `ALL FKL = 0.0315`, `8–16K = 0.0513` (`87.08%`), 全行平均 `Δlogp = +0.8494` (`|Δ|=0.9657`), `L39 = 0.1541 / 0.1443 / 0.1535`。
  - `C13` (`T=3 2P-Mixed + B-kr`): `ALL FKL = 0.0340` (`Top-1 92.52%`), `8–16K = 0.0573` (`84.67%`), 全行平均 `Δlogp = +0.8523` (`|Δ|=0.9767`), `L39 = 0.1596 / 0.1481 / 0.1574`。
  - `C14` (`T=2 2P-Mixed + B-kr`): `ALL FKL = 0.0341` (`Top-1 92.47%`), `8–16K = 0.0570` (`84.79%`), 全行平均 `Δlogp = +0.8384` (`|Δ|=0.9665`), `L39 = 0.1596 / 0.1597`。
  - ※ 上表は `--chunk 1024` 計測値かつ全採点行ベースの `Δlogp`（`C9` 12 文書 14,930 行での教師平均 `logp(</think>) = -29.97`）。学習・本評価時は `--chunk 512` を使用し、また §4(2) の通り Stop-Guard 合否母集団は **`ℓ^T(</think>) >= -12` 行** および **`</think>` 実出現 ±8 トークン** である。よって本番メンテナンス窓初回に実施する **Gate T0-e** にて、**教師・生徒ともに `--chunk 512`** で再測定し、`val_final`（24 件）基準値・上記 Stop-Guard 2 母集団の `C13`/`C14` 基準値および行数・`val_tune`（98 件）step-0 基準値を計測・確定してから Step 1 を開始する（※選定・調整用途には一切使用しない純粋基準計測）。

### 1.2 完了ゲート（Stage 1 目標）

最終評価セット **`val_final`**（Step 0b 同一 **24 件**：`mla_v3/dev` 20 文書 ＋ `recall-eval-16k[0..3]` 4 件〔**実文書数 2**、質問違い 3+1〕、教師 = 同一 `T` 非圧縮 `QSA-GQA Skip ω=0`, 生徒 = `MLA-B4 + 2P-Mixed + B-kr`, `--chunk 512`）および選定用セット **`val_tune`**（**98 件 / 97 独立文書**：未採用 `mla_v3/dev` **80 文書** ＋ 残り独立 `recall-eval-16k` **18 文書**, 8–16K 検出力補完）上で以下を目標とする。なお `val_final` の `recall_8k` 3 件は `mla_v3` 由来のため訓練側と同じ needle プールに属する（in-distribution、`recall-eval-16k` は needle ID 一致 0 の完全独立）。よって `ALL FKL` は全 24 件値と **`recall_8k` 3 件除外（21 件）値** を併記する。

| 指標 | 参考基準 (`C13` / `C14`, `--chunk 1024`) | Stage 1 完了基準（`val_final` 基準, `--chunk 512`） | Stage 2 / B5 移行基準 |
| --- | --- | --- | --- |
| `ALL FKL` (`T=3`, `T=2`) | `0.0340` / `0.0341` | **`< 0.025`**（必須 `< 0.030`；全 24 件 ＋ `recall_8k` 除外 21 件併記） | `≥ 0.030` 残存時 |
| `8–16K FKL` / `Top-1` | `0.0573` (`84.67%`) / `0.0570` (`84.79%`) | **`< 0.035`** / **`≥ 89%`**（`val_final` `2 文書/4 件` 及び `val_tune` `18 文書` 双方を報告） | `< 0.030` 未達なら §3.3 評価 |
| `Δlogp(</think>)`（**`ℓ^T >= -12` 行 / `</think>` 実出現 ±8**） | 全行 `+0.8523`（※両母集団の `C13/C14` 値は **T0-e で確定**） | **`\|Δlogp\| ≤ 0.15`**（`\|Δ\| ≤ 0.35`, EOS 非劣化；全行平均は診断ログ専用） | — |
| `L39 rel_l2`（**`T=3`: `P0 → P1 → P2`** / **`T=2`: `P0 → P1`**） | `T=3`: `0.1596 → 0.1481 → 0.1574` / `T=2`: `0.1596 → 0.1597` | **`T=3`: `P2 < P1 < P0` かつ `P2 ≤ 0.12`** / **`T=2`: `P1 < P0` かつ `P1 ≤ 0.12`** | — |
| **`n_tok = 1` デコード経路**（greedy & Δlogp） | 別カーネル経路 (`MMVQ` / `k_gdn_seq`) | 対教師 greedy 一致 & `</think>` 維持 | — |
| 1M VRAM / DFly2 (`≥200 rounds`) | `5.28 GiB` 空き / `τ=2.000` | **1M 空き `≥ 5.0 GiB`・`Δmean_tau ≥ -0.05`** | — |

---

## 2. システム全体構成（2×V100 32GB ライブストリーミング + 運用手順）

2 枚の V100-32GB を用い、GPU 0 で凍結教師、GPU 1 で生徒トレーナーを実行する。現在稼働中の推論サーバ（`8081` on GPU 1, `8082` on GPU 0）とは VRAM 予算上同居できないため、実学習は **計画メンテナンス窓**（手順：Section 11 の実績と同じ停止・確認・`trap` 自動復旧、`8080` / `8765` 無変更）内で実行する。

```text
+-------------------------------------------------------------------------+
| GPU 0 (V100-PCIE-32GB): Frozen Teacher Process                          |
|   既設 `strata-qsa27b --serve`（無改造）                                 |
|   Model: Qwen3.8-27B-QSA (GQA FP16 KV) + ckpt_200 + --loop-skip-prefill |
|          --loop-passes <T_blk> --loop-cd-omega 0 --max-context 16384    |
|          --chunk 512                                                    |
|   Command: TEACH <eval_start> 248069 /dev/shm/lt_lp_<pid>.fifo \        |
|                  /dev/shm/lt_ph_<pid>.fifo <toks[0..last_win_end]>       |
|   出力順序 (`qwen35_trunk.cu:1307-1357` 準拠):                           |
|     (1) `lt_lp` へ `B <= kMaxVerify(8)` 行単位で FP32 logp 全行→close   |
|     (2) `lt_ph` へ hdr[4] + `[T_blk][n_scored][5120]` FP16 pass_h→close |
+-------------------------------------------------------------------------+
                        │ (Linux pipe buffer, F_SETPIPE_SZ = 1 MiB)
                        ▼
+-------------------------------------------------------------------------+
| Host Pinned Buffer (`~1.95 GiB`) & Non-Blocking FIFO Reader Thread      |
|   `lp_pinned[k_max]` (`4 × 485 MiB = 1,940 MiB`) + `ph_pinned` (`60 MiB`) |
|   `lt_lp` 先頭 prefix を読捨し、`lt_ph` は pass 毎に prefix 読捨→k 窓受信|
+-------------------------------------------------------------------------+
                        │ 窓ごと H2D (1 × 485 MiB `teacher_lp` へ転送)
                        ▼
+-------------------------------------------------------------------------+
| GPU 1 (PG500-216 / V100-32GB): Student Trainer (`strata-loop-train`)    |
|   Model: QSA-MLA-B4 (Q4_K_M-Q8W 凍結) + Option 2P-Mixed + B-kr          |
|          --mla-2p-gen 8192 --mla-2p-mixed --chunk 512                   |
|   起動時チェック: `classify_model()` == Qwen35QsaMla, 全 GDN 層で       |
|                   `ssm_a <= 0` を assert, `cudaMemGetInfo` 内訳出力。    |
+-------------------------------------------------------------------------+
```

### 2.1 `T=3` / `T=2` T ブロック切替方式と Multi-Pass Prefix 同期

1. **T ブロック方式による `T=3` / `T=2` 共訓練（無改造教師 1 プロセス制約への解）**:
   - [`LoopAdapter::load`](../engine/src/adapters/looped_adapter.cu#L600-L958) は起動時に指定された単一の `T` 用に `ri = min(T - 1 - p, ...)` を焼き込むため、`TEACH`（[`qwen35_driver.cu:413-434`](../engine/src/qwen35_common/qwen35_driver.cu#L413-L434)）には `passes` 引数が存在しない。教師 2 プロセスの V100 上同居も不可能（各約 20 GiB）。
   - したがって **T ブロック方式** を採用する：`35 steps (T=3)` → `15 steps (T=2)` を 1 サイクル（50 steps, `T=3` 70% / `T=2` 30%）とし、600 steps で 12 サイクル回す。
   - ブロック境界で GPU 0 教師を `QUIT` → `waitpid` で終了させ、次の `T_blk` で再起動する（再起動所要 ~8 秒 / 50 steps）。学生側は `eff_train[T_blk][p_slot]` を事前に T ごとに構築しておき、AdamW 状態・重み・チェックポイントを切替跨ぎで共有する。
2. **`eval_start`・`win_start` 整列規則・`Multi-Pass Prefix`・連続 $k$ 窓学習**:
   - **ドメイン別 `eval_start`**:
     - Chat 3 ドメイン (`ja_sft`, `thinking`, `code_agent`) 学習時: **`eval_start = max(0, asst_spans[0][0] - 1)`**（位置 `eval_start` が予測する先頭トークン `eval_start + 1 = asst_spans[0][0]` から採点対象とする）。※ なお **`val_final`（24 件）評価時は Step 0b `run_step0b.py` の固定リスト値をそのまま適用** する（`thinking`/`code_agent` の `>= 2K` で `N - 1 - es0 > 2700` の 3 文書のみ `es = N - 1537` となり、28,379 トークン母集団と完全一致する）。
     - `recall` 系（`asst_spans = [[0, N]]`）: **`eval_start = max(0, N - 1 - 512·k)`**（`k=2` 評価時は `N - 1025`）。
     - `en_web`（`asst_spans = [[0, N]]`）: `N < 2048` 時は `eval_start = 0`、`N >= 2048` 時は `eval_start = max(0, N - 1 - 512·k)`。
   - **必須整列制約 **`win_start = eval_start + 512·m`** ($m \in \mathbb{Z}_{\ge 0}$)**:
     - [`run_eval_loop`](../engine/src/qwen35_common/qwen35_trunk.cu#L1238-L1285) は `eval_start` から `max_chunk = 512` 刻みで前進する（GDN はチャンク単位で BF16 状態を丸める）。`(win_start - eval_start) % 512 != 0` だと教師/SCORE とチャンク境界がズレて $G_0 = 0$ が破綻し、また prefix 最終チャンクが 1–15 tok に割れて `k_gdn_seq` や `n_tok <= 8` decode 経路（MMVQ Q8_1）に入ってしまう。
     - よって全 Active 窓は **`win_start = eval_start + 512·m`**（連続 $k \in \{1..4\}$ 窓＝チャンクインデックス $m .. m+k-1$）を必須とし、`</think>` 優先サンプリング時も行 $t$ が次トークン $t+1$ を予測するため **`m = max(0, floor((think_pos - 1 - eval_start) / 512))`** でチャンク境界を選ぶ。**$W_{\text{eff}} < 512$（`floor_mult16(min(512, N - 1 - win_start))`、`32 <= W_eff <= 512`）は文書末尾の最終窓（`N - 1 - win_start < 512`）でのみ許可** し、`N - 1 - win_start < 32` となる末尾窓は不採用とする。
   - **3 段階前進**:
     1. `[0 .. eval_start)` は教師・生徒とも `single_pass_prefill`（512 tok チャンク、`attn_copy_range` により `two_phase_split = floor(eval_start/4)*4` 設定、LoRA 不使用 → prefix 勾配は厳密に 0）。
     2. `[eval_start .. win_start)` は教師・生徒とも **multi-pass no-grad チャンク（512 tok ずつ）** で前進し、Gen バンク（Core Pass ≥ 1 `Q8_0/FP16`・GDN 状態・LoRA）を実運用どおりに更新する（**Truncated BPTT over active window $W_{\text{eff}}$**）。
     3. Active 窓群 `[win_start .. win_start + Σ W_eff)`（1 文書あたり連続 $k \in \{1..4\}$ 窓）で先頭 `15K` プリフィルのコストを償却する。`--mla-2p-gen 8192` とし、文書末尾で `(last_win_end) - two_phase_split <= 8192` を満たさない場合は採用前チェックで弾く（[`latent_project`](../engine/src/qsa27b/qsa27b_engine.cu#L401-L406) の容量超過 `exit(1)` 防止）。
3. **FIFO デッドロック完全回避・`pass_h` パス別読み捨て・エラー時ハング根絶プロトコル**:
   - **拡張子規約**: FIFO パスは両方とも必ず `.fifo` を付ける（`/dev/shm/lt_lp_<pid>.fifo`, `/dev/shm/lt_ph_<pid>.fifo`）。（`open_eval_write` は存在しないパスに通常ファイルを作成するため、作成確認を事前 assert する）。
   - **教師入力の末尾切り詰めとパスごと prefix 読み捨て（`m > 0` での 60 MiB 超過・ズレ防止）**:
     - `TEACH` へ渡すトークン列は最終 Active 窓終端で打ち切り **`n_toks = last_win_end + 1`** とする（これにより余分な suffix を推論せず、`n_scored_t = last_win_end - eval_start = prefix_rows + Σ W_eff`、`prefix_rows = win_start_0 - eval_start` となる）。
     - [`eval_teach`](../engine/src/qwen35_common/qwen35_trunk.cu#L1307-L1357) は **(1) `lt_lp` へ `n_scored_t` 行の `FP32 logp` を書き終えて close した後に** **(2) `lt_ph` へ `hdr[4]` に続けて `for pass = 0 .. T_blk - 1` で各パス `n_scored_t` 行の `FP16 pass_h [5120]` を書き込む**（`[T_blk][n_scored_t][5120]` 順、`m=15, T=3` では全体最大 `240 MiB` に達する）。
     - よってホスト側に **`k_max = 4` 窓分の pinned 受信バッファ（`lp_pinned`: `4 × 485 MiB = 1,940 MiB`、`ph_pinned`: `4 × 15 MiB = 60 MiB`〔＝ `3 pass × 2,048 行 × 5120 × 2 B`〕）** を確保し、リーダスレッドは GPU 側の消費を一切待たずに：
       1. `lt_lp.fifo` の先頭 **`prefix_rows * V * sizeof(float)`** バイトを読み捨て、続く **`Σ W_eff` 行（`≤ 2,048` 行）** を `lp_pinned` へ受信、
       2. `lt_ph.fifo` で `hdr` 検証後、**各パス `p = 0 .. T_blk - 1` ごとに先頭 `prefix_rows * 5120 * sizeof(__half)` バイトを読み捨て、続く `Σ W_eff` 行（`≤ 2,048` 行）だけを `ph_pinned[p]` へ受信** して EOF（余剰バイト 0）を確認する。全 $k$ 窓分のデータと `EVDONE` が揃った時点で GPU 1 側（デバイス上 `teacher_lp` 1 窓 `485 MiB`＋`teacher_ph`）へ順次転送して処理する。
   - **パイプ拡張・`poll()` と `POLLHUP` 規約**: `mkfifo` 直後に `O_RDONLY | O_NONBLOCK` で両 FIFO の読み口を開き、`fcntl(fd, F_SETPIPE_SZ, 1048576)` で 1 MiB へ拡張、`SIGPIPE` は起動時に無視設定。再利用する FIFO 読み口では writer が文書ごとに close するため `poll()` に `POLLHUP` が残り `read() == 0` を返す。よって **リーダスレッドは `POLLHUP` / `read() == 0` 単独をエラー扱いせず**、「(a) 受信済み期待総バイト数 (`n_scored_t * V * 4` および `pass_h`) 達成、(b) 教師 `stdout` の `EVDONE` / `ERR`、(c) `waitpid(WNOHANG)` による教師 pid 生存、(d) 無通信 `timeout_ms = 60000`」の組み合わせのみで完了・障害判定し、最後に `hdr == {kPassHMagic, T_blk, n_scored_t, 5120}` と `EVDONE <n_scored_t>` を assert する。

### 2.2 GPU 1 VRAM 完全バジェット（`V100-32GB`, `ctx=16384`, `W=512`, `T=3`）

| 項目 | 詳細内訳 | 容量 |
| --- | --- | ---: |
| 凍結バックボーン（64 層 + lm_head + norms） | `Q4_K_M-Q8W`（モデル＋常駐表現） | `~17,900 MiB` |
| `Engine` 既存常駐作業域＋`Gemm` scratch | `gemm.scratch()` (`170.0 MiB`) ＋ `mla_tc_*` / `attn_s_f32` (`96 MiB`) / `attn_p_f16` (`48 MiB`) / GDN/FFN バッファ | `~420 MiB` |
| `2P-Mixed` KV + Indexer | Base `ctx=16384 Q4/Q8` + Gen `2p_gen=8192 Q8/FP16` | `~620 MiB` |
| 学習重み＋Optimizer＋`θ_init` | Master F32 (`240 MiB`) + Run F16 (`120 MiB`) + Grad F32 (`240 MiB`) + AdamW `m,v` F32 (`480 MiB`) + `θ_init` F32 (`240 MiB`) ＋ **`alpha_eff/beta_eff` `45` ペア (`12×2 [T=3] + 12×1 [T=2] + coda 9 = 45` × `{α,β}` = `84.4 MiB`)** | `~1,405 MiB` |
| 層境界チェックポイント（**FP32**） | Core `xv` `32` 面 + Coda `x+y` `24` 面 + `anchor/m_prev` = `60` 面 × `512×5120×4 B` (`600 MiB`) + GDN `S_pre/conv_pre` `42` スロット分 (`12×2 + 18`, 各 `1.62 MiB` = `68 MiB`) + `top_blocks` / `n_sel` (`~16 MiB`) ＋ (`--l51-anchor-w` 時 `h51/55/59` `30 MiB`) | `~714 MiB` |
| 単層リコンピュート＋Backward 作業域 | **GDN `S_chk [32, 128, 48, 128]` FP32 (`96 MiB`)**, **WY 4 タイル部分和 (`48×32×4×6401×4 B = 150 MiB`)**, **WY 縮約 `dW/dU/dQ_sc/dK_sc [48, 32, 16, 128]` FP32 (`48 MiB`)**, **MLA `p_win/ds_win [4, 6·W, W]` FP32 (`48 MiB`)** *(Dense `dP/dS` は `attn_s_f32 [96 MiB]` を、`ds_eff` FP16 は `attn_p_f16 [48 MiB]` を当該層の bwd 完了まで in-place 再利用し追加 0)*, **MLA `G^{(g)} [4, W, R]` (`4 MiB`)**, **共有 `gemm_wT` FP16 staging (`W×17408×2 B = 17 MiB`) ＋ FP32 出力 `tmp_out_f32` (`ffn_down` `W×17408×4 B = 34 MiB`)**, `d_out/dq/dc/dc_kvh/q_rope_kvh/dkr/du` + `S_tmp/conv_tmp` (`~56 MiB`) | **`~453 MiB`** |
| Logits / Loss 作業域（GPU 1 上） | Student `logits [W, 248320]` FP32 (`485 MiB`) + `teacher_lp` 1 窓受信用デバイスバッファ (`485 MiB`)＋ `teacher_ph` (`15 MiB`) | `~985 MiB` |
| CUDA Context / cuBLAS ワークスペース | — | `~380 MiB` |
| **GPU 1 合計 / 32,768 MiB** | （起動時に全項目の実確保バイトと `cudaMemGetInfo` を 1 行ずつログ検証） | **`~22.34 GiB`（`22,877 MiB`, 余剰 `~9.66 GiB`）** |

- **ホスト Pinned RAM 別計**: `lp_pinned [4 × 485 MiB]` (`1,940 MiB`) + `ph_pinned [4 × 15 MiB]` (`60 MiB`) + 評価窓メタ = **`~1.95 GiB`**（システム RAM 余裕内に独立確保）。
- **ストリーム非競合**: Forward と Backward は同一ストリーム `eng.st` 上で直列実行し、`gemm.scratch()` を使用する Backward 呼び出し間に Forward の `apply` を挟まないため、`170.0 MiB` スクラッチの競合はゼロ。Dense TC 時の `attn_s_f32` / `attn_p_f16` 再利用も当該 MLA 層 Backward の終了まで生存させることで完全排他とする。

---

## 3. 学習パラメータと `ckpt_200.safetensors` 完全互換仕様

[ckpt_200.safetensors](file:///home/ryu/.cache/huggingface/hub/models--sliderforthewin--Looped-Qwen3.8-27B/snapshots/121768407da1c98dc883dc5b2390cfaa06d234a3/v3.1/ckpt_200.safetensors) の実測ヘッダは **全 683 JSON キー（682 テンソル + `"__metadata__": null`）/ 全 F32 / `62,853,632` パラメータ** である：

| グループ | 実測層内訳 | 要素数 | Stage 1 学習マスク・扱い |
| --- | --- | ---: | --- |
| `workspace_entry` | `norm_s/a`, `entry_{a,b}`, `g_state_{base,pass,rem}`, `g_mix_{base,pass,rem}` | `2,129,920` | `*_pass`/`*_rem` の `[0, 1]` スロットのみ学習、`[2..6]` はマスク外凍結 |
| `core_steps.mixer` (16 層) | `core_steps.{0..15}.mixer.{norm,mix_{a,b},gamma*,dkappa*}` | `23,511,040` | 同上 (`[0, 1]` のみ学習、`[2..6]` は凍結) |
| `core_steps.layer` (GDN 12 層) | `L24,25,26,28,29,30,32,33,34,36,37,38` (`in_proj_{qkv,a,b}`, `out_proj`, `mlp.{up,down}`) | `15,763,200` | 全 LoRA 学習、`{pass,rem}_delta` は `[0, 1]` のみ学習 |
| `core_steps.layer` (MLA 4 層) | `L27,31,35,39` (`q/k/v/o_proj`, `mlp.{up,down}`) | `5,510,400` | `q,o,mlp` 学習、`k_proj.lora_b` は各 head 先頭 64 行（`B-kr`）のみ学習・残り 192 行 (`k_nope`) と `v_proj.*` はマスク外完全凍結 |
| `coda` (`L40..L50`, 11 層) | **GDN 9 層 (`0,1,2,4,5,6,8,9,10`) + MLA 2 層 (`L43, L47`)** | `14,562,816` | GDN+MLA(`q,o,B-kr`)+MLP 学習、`v_proj`/`k_nope` 完全凍結 |
| `coda.11` (`L51` MLA 層) | `self_attn` (`655,360`) + `mlp` (`720,896`) | `1,376,256` | **Stage 1 は全パラメータ凍結 (`train_mask=0`)、ただし Backward は凍結 LoRA 経由で `dx` を厳密逆伝播** |
| **合計** | **全 682 テンソル**（実学習対象 **`59,057,408` 要素**、凍結/未使用 `3,796,224` 要素） | **`62,853,632`** | **WD=0 + 行単位 `train_mask` により凍結/未使用要素は 1 bit も動かない** |

- **Sidecar JSON**: [`looped_adapter.cu:609-617`](../engine/src/adapters/looped_adapter.cu#L609-L617) は `<ckpt>.json` を自動読込するため、保存時は `ckpt.safetensors` と同時に `ckpt.json`（`{"core_start": 24, "core_end": 40, "lora_alpha": 32.0, "coda_lora_layers": 12, "T_max": 4, "num_passes": 4}`）を出力する。
- **`coda.11` (`L51`) 凍結と入力勾配 `dx` 逆伝播**: `L51, L55, L59`（`kDfly2PairedLayers = 3`）の整合保護のため `coda.11` の重み更新は全凍結するが、Forward に LoRA が乗っているため **`L51` の Backward では凍結済みの `q/o/B-kr/mlp` LoRA を通じた入力勾配 `dx += (α/r) A^T B^T dOut`（`coda` は `g = α/r` 固定）を必ず計算** し、`L40..L50`・Core への上流勾配欠落を防ぐ。必要時は `--l51-anchor-w`（`θ_init` で事前 no-grad forward した学生自身の `h51/h55/h59` への相対 MSE）を併用し、Gate T3 で検証する。

### 3.1 `workspace_entry`・`cross_pass_mixer`・`delta`・`alpha/beta`・`B-kr` の厳密式

1. **`cross_pass_mixer` の Forward / 随伴（[`looped_adapter.cu:399-410, 1173-1197`](../engine/src/adapters/looped_adapter.cu#L399-L410)）**:
   $$\text{xv} = x + y_{\text{add}}\;(i>0\text{、}i=0\text{ は }x),\quad \hat s = \mathrm{RMSNorm}(m_{\text{prev}};\,\text{norm},\,\epsilon{=}10^{-5}),\quad \delta = B(A\hat s),\quad x' = (1 + dk)\odot \text{xv} + g\odot \delta$$
   随伴（層入力勾配 $dx'$ と前パス保存値 $m_{\text{prev}}$、mixer 前チェックポイント $\text{xv}$ から）：
   - $dxv = (1 + dk)\odot dx'$ → **直前層残差 $dx$ と $dy_{\text{add}}$ ($i>0$) の両方へ同一値 $dxv$ を流す**
   - $d(dk) \mathrel{+}= \sum_t dx' \odot \text{xv},\quad d(g) \mathrel{+}= \sum_t dx' \odot \delta,\quad d\delta = g \odot dx'$
   - $dB \mathrel{+}= d\delta^\top (A\hat s)$（`gemm_tT`）、$dz = B^\top d\delta$（`gemm_wT`）、$dA \mathrel{+}= dz^\top \hat s$（`gemm_tT`）、$d\hat s = A^\top dz$（`gemm_wT`）
   - `RMSNorm` 随伴（$r = (\tfrac{1}{N}\sum m_{\text{prev},j}^2 + 10^{-5})^{-1/2}$）：
     $$dm_{\text{prev},j} \mathrel{+}= r\,w_j d\hat s_j - \frac{r^3 m_{\text{prev},j}}{N}\sum_{k=0}^{N-1} d\hat s_k w_k m_{\text{prev},k},\quad dw_j \mathrel{+}= \sum_t d\hat s_j \, m_{\text{prev},j} \, r$$

2. **`workspace_entry` の Forward / 随伴（[`looped_adapter.cu:256-297, 384-397`](../engine/src/adapters/looped_adapter.cu#L256-L297)）**:
   $$n_s = \mathrm{RMSNorm}(m_{\text{prev}};\,w_s,\,10^{-5}),\quad n_a = \mathrm{RMSNorm}(\text{anchor};\,w_a,\,10^{-5}),\quad \rho = \tfrac{1}{N}\|n_s\|_2^2 + 10^{-6}$$
   $$R_a = \sqrt{\tfrac{1}{N}\|\text{anchor}\|_2^2 + 10^{-6}},\quad \kappa = \frac{R_a}{\sqrt{\rho}},\quad \hat s_h = \kappa n_s,\quad \text{cat} = [n_s,\,n_a],\quad \delta = B_e(A_e\,\text{cat}),\quad \text{out} = a + g_s\odot(\hat s_h - a) + g_m\odot\delta$$
   where $g_s = \tanh(u_s)$, $u_s = g_{s,\text{base}} + g_{s,\text{pass}}[p_i] + g_{s,\text{rem}}[r_i]$。
   随伴（Pass 入口 `i=0` の逆伝播 $d_{\text{out}}$ より、anchor は凍結のため $d_{\text{anchor}}$ 不要）：
   - $dg_s \mathrel{+}= (1 - g_s^2)\odot \sum_t d_{\text{out}}\odot(\hat s_h - a)$（`base/pass[p_i]/rem[r_i]` 各々へ加算）
   - $dg_m \mathrel{+}= \sum_t d_{\text{out}}\odot\delta,\quad d\delta = g_m\odot d_{\text{out}}$
   - $dB_e, dA_e$ 累積（`gemm_tT`）後、$d_{\text{cat}} = A_e^\top dz$（`gemm_wT`）を $d n_s^{(\text{cat})} = d_{\text{cat},[0,N)}$ と $d n_a = d_{\text{cat},[N,2N)}$ に分割
   - $d\hat s_h = g_s \odot d_{\text{out}}$、両経路の合算：$dn_{s,j} = \kappa\, d\hat s_{h,j} - \frac{\kappa\,n_{s,j}}{N\rho}\sum_k d\hat s_{h,k} n_{s,k} + d n_{s,j}^{(\text{cat})}$
   - $dn_s$ を `norm_s` の RMS 随伴（`eps=1e-5`）へ通して $dm_{\text{prev}}$ と $dw_s$ を得、$dn_a$ を `norm_a` RMS 随伴へ通して $dw_a$ を得る（anchor は凍結のため $da$ 破棄）。

3. **`pass_delta` / `rem_delta` & `alpha_eff` / `beta_eff` & `B-kr` 逆伝播**:
   - コアゲート $g_{p_{\text{slot}}}[k] = \frac{\alpha}{r}(1 + \text{pd}[p_i,k] + \text{rd}[r_i,k])$（$p_i=\min(p_{\text{slot}}, \text{max\_slot})$, $r_i=\min(T-1-\text{pass}, \text{max\_slot})$）：$d(\text{pd}[p_i,k]),\, d(\text{rd}[r_i,k]) \mathrel{+}= \frac{\alpha}{r} dg_{p_{\text{slot}}}[k]$。`coda_loras` は実装上パス非依存（`p_slot = 0`, $g = \alpha/r$ 固定）。
   - **GDN `in_proj_{a,b}`（FP32 `f32mm` 経路 ＋ `diag(g)` 厳密展開）**:
     [`k_fold_lora_f16_to_f32`](../engine/src/adapters/looped_adapter.cu#L234-L242) は **`eff = base + B · diag(g) · A`**（`FP32 [48, 5120]`）を生成し、Forward は [`TrunkEngine::f32mm`](../engine/src/qwen35_common/qwen35_trunk.cu#L405-L416)（`cublasSgemm` on FP32 `h`）を実行する。よって Backward では **`dequant_to_f16` の `gemm_wT` は使わず**、
     - 入力勾配：**`dh += eff_α^T dα + eff_β^T dβ`**（**FP32 `cublasSgemm`**、`f32mm` 転置）
     - 効果重み勾配：**`d_eff_α = dα^T h`**, **`d_eff_β = dβ^T h`**（**FP32 `gemm_tT`**、`0.98 MB`）
     - LoRA 展開（`gemm_tT` / 小行列 FP32 演算、$r=16$）：
       $$dB \mathrel{+}= d_{\text{eff}}\, A^\top \mathrm{diag}(g),\qquad dA \mathrel{+}= (\mathrm{diag}(g)\, B^\top)\, d_{\text{eff}},\qquad dg[k] \mathrel{+}= \langle B[:, k],\, d_{\text{eff}}\, A[k, :]^\top \rangle$$
   - MLA `B-kr`：`kr_delta` の勾配より `gemm_tT` で得た `d(B_kr) [4×64, 16]` を `k_proj.lora_b` の各ヘッド先頭 `64` 行にのみ加算（下位 192 行 `k_nope` は `train_mask=0`）。

### 3.2 GGUF ヘッド順列 (`PERM_*`) の非対合性と往復互換

[`looped_adapter.cu:658-693`](../engine/src/adapters/looped_adapter.cu#L658-L693) の `perm_v[i] = (i % HK) * v_per_k + (i / HK)`（`HK=16, v_per_k=3`）は **`perm(1)=3, perm(3)=9` であり対合（involution）ではない**。
- **正しい逆置換**: ロード時は `dst[i] = src[perm_v[i]]`（gather）であるため、保存時は **`dst[perm_v[i]] = src[i]`（scatter）** で逆変換する。
- GPU 上の学習用マスタテンソルは GGUF 順列状態のまま計算・更新し、`safetensors` 書出時にホスト上で `PERM_ROWS_HV`・`PERM_ROWS_GDN_QKV`・`PERM_COLS_GDN_OUT` の厳密 scatter 逆置換を適用する（Gate T0-b でランダム行列および `ckpt_200` に対し、全 682 テンソルの **テンソル単位形状・dtype・ビット一致** として `load∘save = id` と `save∘load = id` の両方向を検証）。

### 3.3 Stage 2 拡張（Stage 1 未達時の分岐）

Gate T2（`val_final` 24 件、`--chunk 512`）で `ALL FKL ≥ 0.030` または `8–16K FKL ≥ 0.035` の場合は：
1. **Stage 2 (`w_dkv` LoRA, `~0.6M` パラメータ)**: `L27,31,35,39,43,47`（`L51` 除く）の `w_dkv` に `r=16` LoRA を追加（[`looped_adapter.cu:969`](../engine/src/adapters/looped_adapter.cu#L969) の未消費テンソルエラー対策として `--loop-ec-mla` 対応を追加）。
2. **Phase B5**: プロンプト共有 `Q4/Q8` 誤差の物理回復が必要な場合、疎選択＋マルチパス共分散による `U_0` 更新＋残差基底 $U_{\text{err}}$ へ進む。

---

## 4. 損失関数と勾配数式（正規化・マスキング・Stop-Guard）

位置 $t \in [0, W_{\text{eff}})$（`win_start + W_eff <= N - 1`）の行 $t$ は **次トークン `win_start + t + 1` を予測** するため、有効損失トークンマスクを **`m_t = 1[(win_start + t + 1) ∈ asst_spans]`**（`Σ_accum m_t` は勾配累積 8 窓合算 $M_{\text{norm}}$ で正規化；サンプラで `M_norm > 0` を保証しつつ、万一 **`M_norm == 0` となったステップは警告出力のうえ Optimizer 更新をスキップ**）と定義する：

1. **全語彙ハイブリッド蒸留 (`k_hybrid_kl_bwd`, ブロック内縮約 FP64)**:
   - `k_eval_kl_f32`（[`qwen35_common_kernels.cuh:1389-1435`](../engine/src/qwen35_common/qwen35_common_kernels.cuh#L1389-L1435)）と同じ FP64 ブロック縮約＋数値安定 LogSoftmax で $\text{RKL}_t = \sum_v p^S_t[v](\ell^S_t[v] - \ell^T_t[v])$ と FKL を算出。
   - 勾配（`k_hybrid_kl_bwd` 内で全 248,320 要素一括計算、デバッグ時 $|\sum_v dz_v| < 10^{-5}$ アサート）：
     $$dz_{\text{kl}, t}[v] = \frac{m_t}{M_{\text{norm}}} \Big[ 0.8\,(p^S_t[v] - \exp(\ell^T_t[v])) + 0.2\,p^S_t[v]\big((\ell^S_t[v] - \ell^T_t[v]) - \text{RKL}_t\big) \Big]$$
2. **確率加重型非対称 Stop-Guard**:
   - **教師基準の統一**: 本設計（および 第 12 章）では Step 0b / Section 11 の主指標と揃え、**同一 `T` の非圧縮 `QSA-GQA (ω=0)` 教師** を正準ターゲットとする（Section 10.4 記載の `n_tok=1` / `T=1` 参照案ではなく、同一 `T` 教師なら全構成で整合する）。
   - **確率依存 Ramp 重み・母集団整合**: Step 0b `C9` Reasoning 12 文書（14,930 行）では教師の `logp(</think>)` 行平均が **`-29.97`（全 12 文書とも `-27〜-35`）** である。確率 `e^-30` の行は生成に実質無関係であり、KL 重み・Ramp 重みともにほぼ 0 となるため、`k ∈ {248069 (</think>), 248046, 248044}` に対し：
     $$w^{\text{stop}}_{t,k} = \mathrm{clip}\!\left(\frac{\ell^T_t[k] + 12}{8},\, 0,\, 1\right)$$
     （既定下限 `0.0`、あるいは診断アブレーション用オプションとして下限 `0.02` を保持）を導入し、`Δ = ℓ^S_t[k] - ℓ^T_t[k]` に以下を適用する：
     - `k = 248069`: $g_k = \lambda_{\text{stop}}\frac{m_t w^{\text{stop}}_{t,k}}{M_{\text{norm}}}\big(\mathrm{huber}'_{0.1}(\Delta) + \max(0, \Delta)\big)$（初期 $\lambda_{\text{stop}} = 0.05$、毎ステップ $\|dz_{\text{stop}}\|/\|dz_{\text{kl}}\|$ を計測し上限 `0.5` を超える場合は動的スケーリング）。
     - EOS (`248046, 248044`): 対称 `0.25 × huber'_{0.1}(Δ)` で思考長大化・EOS 遅延を防止。
   - **ロジット変換・集計母集団**: `k_hybrid_kl_bwd` 内部で直接 $dz_t[k] \mathrel{+}= g_k,\; dz_t[v] \mathrel{-}= \big(\sum_{k'} g_{k'}\big) p^S_t[v]$ を合算しゼロ和を保つ。評価時は全 248,320 logp から **合否指標である「`ℓ^T(</think>) >= -12` 行」および「`</think>` 実出現 ±8 トークン」「EOS 2 種」** に加え、診断専用の **「全採点行平均」「マスク内全行」** もすべて計算して記録する（`eval_teach` が `logp` を出力済みのため教師側変更不要）。
3. **Core 出口 (`L39`) パス収縮 MSE（$\sum_p w_p = 1.0$ 正規化）**:
   $$\mathcal{L}_{\text{L39}} = \frac{1}{M_{\text{norm}}}\sum_{t=0}^{W_{\text{eff}}-1} m_t \sum_{p=1}^{T-1} w_p \frac{\|m^S_{p,t} - m^T_{p,t}\|_2^2}{\|m^T_{p,t}\|_2^2 + \epsilon}$$
   重みは正規化し、**`T=3`: $w_1 = 2/7,\; w_2 = 5/7$、`T=2`: $w_1 = 1.0$** とする（`T=3` と `T=2` の総和一致で共有パラメータへの勾配スケール差 `40%` を解消）。また、massive activation 分母飽和の比較評価用に RMSNorm 後空間 `m̂` での MSE も副診断ログへ記録する。
4. **Decoupled Anchor 正則化（`WD = 0`）**:
   - `weight_decay = 0.0` とし、`train_mask == 1` の要素に限り AdamW ステップ末尾で $\theta \leftarrow \theta - \text{lr}\cdot \lambda_{\text{anchor}} (\theta - \theta_{\text{init}})$（$\lambda_{\text{anchor}} = 10^{-3}$）を直接適用する。マスク外・未使用要素には `grad / m / v / param` のいずれにも一切書き込まない。

---

## 5. CUDA Backward カーネル詳細設計（全実走経路網羅）

### 5.1 Backward GEMM 2 系統分離 (`ops::bwd::gemm_wT` vs `gemm_tT`) と `mm_head` Forward

- **Student Head Forward（`eval_score` / 推論と完全一致）**:
  `W_eff` 全体を `run_eval_loop` と同じく **`for off = 0; off < W_eff; off += kMaxVerify`**（`TrunkEngine::kMaxVerify = 8`）で回し、`k_rms` → `mm_head(m->lm_head, ...)` を実行して `logits [W_eff, V]`（FP32）を得る（これにより `mm_head` が使う `T <= 8` Q8_1/HMMA 経路と完全に一致する）。`k_hybrid_kl_bwd` で `dz [W_eff, V]` を算出する。
- **Backward GEMM の 2 系統完全分離**:
  `cublasGemmEx(CUBLAS_COMPUTE_32F)` は A/B 同型必須であり、かつ勾配 `dz`（`1e-6〜1e-9`）の素の FP16 化はサブノーマル付近でアンダーフローする。一方で **行ごとの 2 べきスケーリング $2^{-e_t}$ は出力にトークン軸 `t` が残る GEMM（$dX = dY \cdot W$）でのみ $2^{e_t}$ を掛け戻せる**。もし **`t` を足し込む GEMM（$dW = dY^\top X$ や $dc_j = \sum_t p_{t,j} d\text{Out}_t$）** に行スケールを掛けると勾配の小さい行が $2^{-e_t}$ 倍に増幅されたまま加算され戻せなくなる（`T=512, r=16`, スケール $2^{-30}..2^{-9}$ の検算で **相対誤差 0.92**）。よって `ops::bwd` は以下の 2 ランチャを厳密に分ける：

  1. **`ops::bwd::gemm_wT`（出力に `t` または `(h, t)` が残る GEMM 専用：行スケール FP16 HMMA + FP32 累積）**:
     - **対象一覧**: 凍結量子化投影（`lm_head`, `attn_o`, `wq`, `w_dkv`, `w_kr`, `ssm_out`, `in_proj_qkv`, `zg`, `ffn_up/gate/down`）、凍結 FP16 投影（`w_vb_f16`, `w_kb_f16`, `w_uk_raw_f16`）、LoRA/mixer の活性化逆伝播（`dz = B^T dOut`, `dx += A^T dz`, `d_cat = A_e^T dz`）、Dense MLA の `dP = d_out_lat · C^T` と `dq_lat = ds_eff · C`, `dq_rope = ds_eff · Kr`。
     - **ステップ**:
       1. `k_row_pow2_scale_f16(src_f32, ld_src, dst_f16, e_pow2, rows, cols)`: 各行の `row_max = max_{c < cols} |src[row * ld_src + c]|` を求め：
          - **`!isfinite(row_max)`**: デバイス異常フラグを立て当該ステップを即座に中止（NaN/Inf 伝播防止）。
          - **`row_max == 0.0f`**（`m_t=0` 等）：`log2f(0)` を呼ばず **`e_row = 0`・`dst = 0.0h`**。
          - 通常時：`e_row ∈ [-126, 15]` を選び $2^{-e_{\text{row}}}$ 倍して `[0.5, 1.0)` へ収め `dst[row * cols + c]` へ `__half` 化。（※ 2 のべき乗倍自体は仮数ビットを破壊しないが、`__half` 化自体は通常の FP16 10-bit 仮数丸めを行う。目的はサブノーマルによる指数情報喪失を防ぐことにある）。
       2. タイル先頭ポインタ `w_tile = (const uint8_t*) w.d + (size_t) off * quant_row_bytes(w.type, n_in)` を `gemm.dequant_to_f16(w.type, w_tile, gemm.scratch(), R_tile, n_in)` で展開し、`cublasGemmEx(OP_N, OP_N, ..., CUBLAS_COMPUTE_32F)` で FP32 出力 `tmp_out_f32` を得る。
       3. `k_row_pow2_unscale_accum(tmp_out_f32, e_pow2, dst_f32, beta, rows, out_cols)`: 行ごとに $2^{e_{\text{row}}}$ を掛けて `dst_f32` へ加算する。
     - **`lm_head` スライスと汎用タイル行数式**:
       - `gemm.scratch()` のバイト容量 $\text{scratch\_bytes} = \text{gemm.scratch\_elems()} \times 2 = m.\text{n\_ff} \times m.\text{n\_embd} \times 2 = 178,257,920\text{ B} \;(\text{170.00 MiB})$ に対し、タイル行数は必ず以下の一般式で算出し `assert(R_tile >= 1)` とする（旧固定値 `R_tile_f32 = 8192` は `ffn_down` で 340 MiB > 170 MiB となり範囲外書込になるため廃止）：
         $$R_{\text{tile}} = \min\!\left(n_{\text{out}},\; \left\lfloor \frac{\text{scratch\_bytes} - \text{pad}}{\text{bytes\_per\_elem} \cdot n_{\text{in}}} \right\rfloor\right)$$
         - 通常 FP16 経路 (`bytes_per_elem = 2`, `pad = 0`): `n_in = 5,120` で上限 `17,408`（`ffn_gate/up` は 1 タイル、`lm_head [248320, 5120]` は **`R_tile = 16,384`** × 15 タイル ＋ 最終 16 タイル目 **`2,560`** 行）、`ffn_down` (`5,120 × 17,408`) は上限 `5,120`（1 タイル）。
         - **`lm_head` スライス**: `dz` の行ストライド **`ld_src = 248,320`** のまま列方向を `[off .. off + R_tile)`（`rows = W_eff`, `cols = R_tile`）で切り出して共有 FP16 ステージング `W × 17408 × 2 B`（`17 MiB`）へ変換し、**タイルごとに `e_pow2` を計算・解除加算** する（242.5 MiB 一括変換不要）。Dense TC の `dq` (`[4, 6*W, L_cur]`) 用 FP16 ステージングは dead となった `attn_p_f16`（`48.1 MiB`）を再利用し追加 0。
         - **`--bwd-fp32-gemm`** (`bytes_per_elem = 6`, `pad = 256`、`gemm.scratch()` 下位に FP16 `R_tile·n_in·2 B` を展開し 256B アライン後の上位へ FP32 `R_tile·n_in·4 B` 変換して `cublasSgemm`): `n_in = 5,120` で上限 **`5,802` 行**、`ffn_down` (`n_in = 17,408`) で上限 **`1,706` 行**（例 `1,280` × 4 タイル）。

  2. **`ops::bwd::gemm_tT`（`t` を縮約する全 GEMM 専用：FP32×FP32 `cublasSgemm` / `cublasSgemmStridedBatched`、行スケール厳禁）**:
     - **対象一覧**: **すべての学習対象 LoRA 重み勾配**（`GdnQkv`, `GdnOut`, `AttnQ`, `AttnO`, `B-kr`, `MlpUp/Down`, Stage 2 `w_dkv` の `dA, dB`）、`workspace_entry`（`dA_e, dB_e`）、`cross_pass_mixer`（`d(mix_a), d(mix_b)`）、GDN folded 効果重み勾配（`d_eff = dα^T h, dβ^T h` と `dA/dB` 連鎖律）、および Dense/Sparse 双方の **MLA 窓内 KV 勾配**（`G^{(g)} = ds_win^T q_lat`・`p_win^T d_out_lat`・`dkr = ds_win^T q_rope_kvh` ならびに **`d_ir` 算出用の確定内積元**）。（※ なお GDN `alpha_eff / beta_eff` の活性化勾配 `dh += eff_α^T dα + eff_β^T dβ` も元々 FP32×FP32 の `f32mm` 転置であり、量子化展開 `gemm_wT` ではなく直接 FP32 `cublasSgemm` を用いる）。
     - **Forward 入力厳密整合**: LoRA `dA`（Forward が `x16` を乗じた経路）は **`x16` を FP32 へキャストして入力** し、GDN `d_eff` は Forward (`f32mm`) と同じく **FP32 `h` をそのまま入力** する。計算量は LoRA `r=16` で `~0.3 GFLOP/枚`、mixer `~0.7 GFLOP`、MLA 窓内 KV 勾配（`p_win^T d_out_lat` + `ds_win^T q_lat` + `ds_win^T q_rope_kvh`）が 1 層 **`~12.9 + 0.8 ≈ 13.7 GFLOP`**（14 層計 **`~190 GFLOP`**、V100 上で窓あたり数十 ms）のため FP32 `Sgemm` が一切律速しない。

### 5.2 チェックポイント（FP32）と `TrainPlan : LoopedPlan` 非破壊単層リコンピュート

`TrainPlan` は [`LoopedPlan`](../engine/src/adapters/looped_adapter.cuh#L144-L176) を **直接継承 (`TrainPlan : public LoopedPlan`)** し、`run_layers` / `workspace_entry` / `cross_pass_mixer` を複製せず共有して $G_0 = 0$ を保証する。[`LoopedPlan`](../engine/src/adapters/looped_adapter.cuh#L144) に軽量 protected フック `on_layer_in(step_k, lid, pass, x_ptr, y_ptr)` と `on_attn_selected(slot, d_top_blocks, d_n_sel)` を設け、`TrainPlan` 側が `cur_step_k_` を追跡しつつ Core `2×16=32` + Coda `24` ステップの境界値を **FP32** で保存する（推論時 `TrainPlan` 未使用ではオーバーヘッド 0・CUDA Graph ノード数完全不変）：
- **保存項目**: Core 各層＝**mixer 前 `xv`（`x + y_add`）FP32** + パス入口 `m_prev` FP32（各パス 1 面）＋ `anchor` FP32（1 面）；Coda 各層＝**`x + y`（融合残差適用済み状態）FP32**（`l == ce` は `y=0`）。GDN 42 スロット分は入口 `S_pre [128,48,128] BF16`・`conv_pre [10240,3] FP32`、MLA 14 層分は `on_attn_selected` フック経由で退避した `top_blocks [W_eff, 512]` と `n_sel [W_eff]`。
- **非破壊リコンピュート**: Backward で層 $k$ を展開する際、GDN は保存 `S_pre/conv_pre` を共有作業スロット `S_tmp/conv_tmp` へ複製してから Forward を再実行し（本番 KV・状態スロット無変更）、MLA は **`latent_project_recompute`**（`c_raw, kr_raw, u_f32` のみを計算し **`c_kv/k_rope/inv_rms/idx_*` へ一切書き込まない**）を呼ぶ（Gate T0-d でリコンピュート後の KV/`idx`/`S`/`conv` ハッシュ不変を assert）。

### 5.3 GDN WY チャンク Backward（実走経路 `k_gdn_wy_*` 完全一致）

`W_eff` は 16 の倍数（`>= 32`, `> gemm_t = 8`）に丸めるため、Forward は常に `k_conv_prefill` → `k_gdn_wy_prep` → `k_gdn_wy_recur`（S を **`sm_S_f32` FP32** で全チャンク通し維持し最終のみ BF16 書込）→ `k_gdn_rmsnorm_gate` を走る。Backward も **100% 同一の Chunk-WY 計算グラフ** を逆に辿る：

1. **リコンピュート時保存**:
   - `k_gdn_wy_recur_ckpt`（Forward と数値演算完全同一・各チャンク入口の `S_chk[chk, 128, HV, 128]` を **FP32** で書出すのみ追加：`32×128×48×128×4 = 96.0 MiB`、`S_end` と `gdn_oraw` が `k_gdn_wy_recur` とビット一致することを Gate T0-d で検証）により、`W, U, Q_sc, K_sc, L, G_end` と `S_chk [n_chunks]` を保持。
2. **出力 LoRA & NormGate (`k_gdn_rmsnorm_gate_bwd`)**:
   - `d_y` → `ssm_out` (`gemm_wT`) + `GdnOut` LoRA 勾配（`dz/dx`: `gemm_wT`, `dA/dB`: `gemm_tT`）→ `k_gdn_rmsnorm_gate_bwd`（`eps = m->eps`, `1/sqrt(mean(o_raw^2)+eps)` 連鎖微分＋`d_silu(z)` 微分）→ `dO_raw [n_chunks, 16, 48, 128]` と `dz`（→ `zg` 経由で `dh`）。
3. **WY チャンク逆伝播 (`k_gdn_wy_recur_bwd`, `dim3(HV=48, 4)` ブロック, `32` 列タイル並列・atomic ゼロ)**:
   - チャンク `chk = n_chunks - 1` down to `0` につき、入口状態 $S = S_{\text{chk}}[\text{chk}]$、$\Delta = U - W S$、下三角行列 $L$ ($16\times 16$)・スケール $\alpha_0 = \frac{1}{\sqrt{128}}$ に対し（[`qwen35_common_kernels.cuh:610-700`](../engine/src/qwen35_common/qwen35_common_kernels.cuh#L610-L700) の $O = \alpha_0(Q_{sc} S + L\Delta), \; S_{\text{end}} = g_{\text{end}} S + K_{sc}^\top \Delta$ より）：
     $$d\Delta = \alpha_0\, L^\top dO + K_{sc}\, dS_{\text{end}}, \qquad dS = g_{\text{end}}\, dS_{\text{end}} + \alpha_0\, Q_{sc}^\top dO - W^\top d\Delta$$
     $$dU = d\Delta,\quad dW = -d\Delta\,S^\top,\quad dQ_{sc} = \alpha_0\, dO\,S^\top,\quad dK_{sc} = \Delta\,dS_{\text{end}}^\top,\quad dL = \alpha_0\, dO\,\Delta^\top,\quad dg_{\text{end}} = \langle dS_{\text{end}}, S\rangle$$
   - **列縮約 4 タイル決定論的合算**: 上記のうち **`dW`, `dQ_sc`, `dK_sc`, `dL`, `dg_end` の 5 つすべて** が列 `c` を縮約するため、32 列タイル `4` 本それぞれの部分和を専用バッファ `[48, n_chunks<=32, 4, 3×16×128 + 16×16 + 1]` FP32（**`150 MiB`**）へ書出し、次段カーネルで 4 タイルを加算して確定（`dW/dU/dQ_sc/dK_sc [48, 32, 16, 128]` **`48 MiB`**、atomic ゼロ・完全決定論的。`dS_end` は次チャンクで `dS` へ引継ぎ窓先頭で破棄、BF16 状態丸めは STE）。
4. **`k_gdn_wy_prep_bwd`（`HV=48` × `n_chunks`, 16×16 行列を SMEM で厳密展開）**:
   - 下三角逆行列 $M = (I + A)^{-1}$ の恒等式 $(I+A)M=I$ より **ループなしの閉形式随伴**：
     $$dM_{i,j} = \sum_{d=0}^{127} \Big( dW_{i,d} \, \beta_j e^{C_j} k_{j,d} + dU_{i,d} \, \beta_j v_{j,d} \Big)\;(j \le i),\qquad dA = \mathrm{strict\_lower}\!\left(-M^\top \, dM \, M^\top\right)$$
   - `dW, dU, dQ_sc, dK_sc, dL, dA, dg_end` から $dq, dk, dv$ ($16\times 128$)、$d\beta$ ($16$)、および **`C_end = C_{15}` 経由項を含む** 累積対数減衰勾配 $dC_j$ ($j \in \{0..15\}$) を算出する：
     $$dC_j \mathrel{+}= \langle (M^\top dW)_j,\, \beta_j e^{C_j} k_j \rangle + \langle dQ_{\text{sc},j},\, Q_{\text{sc},j} \rangle - \langle dK_{\text{sc},j},\, K_{\text{sc},j} \rangle + \sum_{m=0}^{15} (dL \odot L + dA \odot A)_{j,m} - \sum_{i=0}^{15} (dL \odot L + dA \odot A)_{i,j}$$
     $$dC_{15} \mathrel{+}= \sum_{i=0}^{15} \langle dK_{\text{sc},i},\, K_{\text{sc},i} \rangle + dg_{\text{end}}\, g_{\text{end}}$$
     続いて逆累積和 $d(\text{gate}_{t_0+i}) = \sum_{m=i}^{15} dC_m$ を得る。
   - **GQA V-to-QK 集約**: `h_v = 48`, `h_k = 16`（`qh = head % 16`）のため、各 `qh` に対する 3 個の V ヘッド（`head ∈ {qh, qh+16, qh+32}`）の `dq`, `dk` を決定論的バッファで加算して `d(hc_b) [W_eff, 10240]` とする。
5. **Conv1d + SiLU + QK L2-Norm & `alpha`/`beta`/`qkv` 逆伝播**:
   - `k_conv_bwd`: 因果 4-tap `conv`（窓内の前 3 トークン `conv_pre` は凍結済みまたは前チャンク由来なので窓内 `[0..W_eff)` の `d_qkv` のみ出力）→ `L2-norm`（2*HK ヘッド）＋ `SiLU'` 逆伝播。
   - `k_gdn_gb_bwd` (`d_gate, d_beta` + `L.dt, L.ssm_a` ヤコビアン → §3.1 (3) の **FP32 `cublasSgemm`** で `dh += eff_α^T dα + eff_β^T dβ`、**FP32 `gemm_tT`** で `d_eff → dA, dB, dg`)、および `qkv`/`zg`（`dz/dx`: `gemm_wT`、`dA/dB`: `gemm_tT`）を合算し `k_rms_bwd(eps=m->eps)` を経て `dx_in` へ返す。

### 5.4 Sparse + Dense Absorbed QSA-MLA Backward（`2P-Mixed` / Coda `Q4` 両対応）

推論時は [`qsa27b_engine.cu:608-728`](../engine/src/qsa27b/qsa27b_engine.cu#L608-L728) において、**(a) Dense TC 経路**（`p0 + W_eff <= kMaxAllBlocksL(2052)` かつ全ブロック選択時）と **(b) Sparse WMMA Flash 経路**（`2052` 超または疎選択時）が分岐する。設計では**両経路に厳密対応**する。

1. **共通出力 Epilogue 随伴・バッファゼロクリア（`attn_o` → `k_mla_v_gate_unpack_bwd` → `w_vb_f16`）**:
   - **層ごとのゼロクリア共通必須**: Dense TC / Sparse WMMA いずれの経路でも、層 Backward 開始時に必ず `cudaMemsetAsync(p_win, 0, eng.st)` および `cudaMemsetAsync(ds_win, 0, eng.st)` を実行する（非因果列・非選択要素への旧層値・ゴミ値残留を完全に防止）。
   - `d_y` → `gemm_wT(A.gqa.wo)` + `Proj::AttnO` LoRA 勾配（`dz/dx`: `gemm_wT`, `dA/dB`: `gemm_tT`）→ `d_att [W_eff, 24, 256]`。
   - [`k_mla_v_gate_unpack`](../engine/src/qsa27b/qsa27b_engine.cu#L744) の `gate` は **`qg [W_eff, H, 2·HD]` のヘッドごと後半 256 要素（`src[HD + i]`、インターリーブ）**（`k_mla_q_prep` L1689-1699）である。`k_mla_v_gate_unpack_bwd` で `d(mla_ctx) = d_att * σ(gate)` と `d_gate = d_att * mla_ctx * σ(gate) * (1 - σ(gate))` へ分離し、`d(mla_ctx)` を凍結 `A.w_vb_f16` 経由（`gemm_wT`）で **`d_out_lat [4, 6·W_eff, R]`**（Forward `mla_out_lat_f16` と同一 `[4, 6*W_eff, R]` 配列順）へ射影する。同時に `q_rope [W_eff, 24, 64]` も同順 **`q_rope_kvh [4, 6·W_eff, 64]`**（`3 MiB`）へ展開する。
   - `D_t^h = <d_out_lat^h_t, out_lat^h_t>` を軽量前カーネルで算出しておく（Dense/Sparse 共通）。
2. **経路 (a) Dense TC Backward (`k_mla_bwd_dense`, `L_cur = p0 + W_eff <= 2052`)**:
   - リコンピュート終了時点で既存 [`attn_s_f32` / `attn_p_f16`](../engine/src/qsa27b/qsa27b_engine.cu#L314-L315)（`[4, 6·W_eff, L_cur]`）には因果 softmax 重み $P^h_{t,j}$ が保持されている。
   - ① `gemm_wT` により **`dP = d_out_lat · C^T`** を **`attn_s_f32` へ in-place 上書き** する（追加 VRAM `0 MiB`、`sr` 退避不要）。
   - ② `k_mla_tc_bwd_softmax` が `attn_p_f16` ($P$)、`attn_s_f32` ($dP$)、`D_t`、および `inv_rms` を読み、`ds_win` への 0 初期化済み状態から全 $j \in [0, L_{\text{cur}})$ について：
     - 因果範囲 $j \le p_0 + t$ では **`ds_eff^h_{t,j} = P^h_{t,j}(dP^h_{t,j} - D^h_t) · ir_{g(h),j} · scale`**、非因果範囲 **`j > p_0 + t` では明示的に `0.0f`** を `attn_s_f32` へ書き、
     - 窓内因果要素 $j \in [\text{win\_start}, \text{win\_start}+W_{\text{eff}})$（$j \le p_0 + t$）のみ **`p_win [4, 6·W_eff, W_eff]`** と **`ds_win [4, 6·W_eff, W_eff]`**（`ds_eff` 値）へ書く（`d_ir` のCTA間累積は行わない）。
   - ③ **`dq_lat = ds_eff · C`**, **`dq_rope = ds_eff · Kr`** を **`gemm_wT`**（出力 `(h,t)` 残存、FP16 ステージングは dead となった `attn_p_f16 [48.1 MiB]` を再利用）で算出し、窓内 KV 勾配 **`dc, dkr, d_ir` は工程 4 の `gemm_tT` ＋確定恒等式** で算出する。
3. **経路 (b) Sparse WMMA Backward (`L_cur > 2052`, `k_mla_bwd_dq_sparse` + `gemm_tT`)**:
   - リコンピュート時は `_lse` 出力付きの学習専用フラッシュ変種 `launch_qsa_mla_sparse_flash_wmma(_2p)_with_lse`（[`d_mla_sparse_flash_wmma`](../engine/src/qsa27b/qsa27b_kernels.cuh#L2543-L2790) のエピローグで `sh_m + logf(sh_l)` を 1 ストアするのみ、通常推論カーネル無変更）で `lse [W_eff, H]` を得る（`k_qsa_mla_splitk_merge_lse` は decode 専用であり不使用）。
   - **`k_mla_bwd_dq_sparse`**: 元の KV タイル 32 行を **16 行へ半減** し（`R=512` 時 SMEM 内訳：`q_lat 24,960 + d_out 24,960 + c 16,640 + qr 4,896 + kr 9,216 + s/dp/ds/ir/lse ≈ 92.1 KB`、`static_assert(kSmemBytes <= 98304)` 必須；forward 実績 `93,632 B` と同程度・`D_t` 事前分離済み）、Forward [`d_mla_sparse_flash_wmma`](../engine/src/qsa27b/qsa27b_kernels.cuh#L2622-L2626) と **完全に同一の `n_kv = n_sel * 4 + (pos - tail_start + 1)`**（`top_blocks[0..n_sel)` に加えて **`top_blocks` 外の自ブロック末尾 1–4 トークン `[tail_start .. pos]`** を含む、`tail_start = (pos/4)*4`）を走査する（`d_ir` 累積・atomic 一切無し）：
     - 全 `n_kv` に対し `ir_{g(h),j} · scale` 込みで **$dq^h_{\text{lat}, t}, dq^h_{\text{rope}, t}$** のみを算出し、
     - そのうち窓内キー $j \in [\text{win\_start}, \text{win\_start}+W_{\text{eff}})$ にヒットした全要素（末尾トークン含む）を 0 クリア済み **`p_win [4, 6·W_eff, W_eff]`** と **`ds_win [4, 6·W_eff, W_eff]`**（`ds_eff = ds^h_{t,j} · ir_{g(h),j} · scale`）へ書き出す。
4. **KV 3 経路随伴（`gemm_tT`＋`d_ir` 確定恒等式）・ヘッド総和・STE・`q_norm` 逆伝播（Dense/Sparse 共通）**:
   - **クエリ勾配（全 `n_kv` 由来）**:
     $$dq^h_{\text{lat}, t} = \sum_j ds^h_{t,j}\,\text{ir}_{g(h),j}\,\text{scale}\; c_j,\qquad dq^h_{\text{rope}, t} = \sum_j ds^h_{t,j}\,\text{ir}_{g(h),j}\,\text{scale}\; kr_{g(h),j}$$
   - **窓内 KV 勾配（`t` 縮約はすべて FP32 `gemm_tT`：`cublasSgemmStridedBatched` on `[4, 6·W_eff, W_eff]`, atomic ゼロ・決定論的）**:
     まず KV ヘッド別（`batch = 4`）に **$G^{(g)}_j = \sum_{h=6g}^{6g+5}\sum_t ds^h_{\text{eff}, t, j}\, q^h_{\text{lat}, t}$**（`[4, W_eff, R]` = `4 MiB`、4 ヘッド合算前に保持）と `P^T d_out_lat [4, W_eff, R]`、および **`dkr_{g,j}`** をすべて `gemm_tT` で算出し、位置 `(g, j)` ごとの要素積カーネルで **`dc_j`**（4 ヘッド合算）と **`d_ir_{g,j}`**（追加の `t` 縮約なし・直接和との相対差 `3.9e-16`；`c_j, kr_{g,j}` は Forward が実際に参照した窓内量子化/FP16 KV の復元値を使用）を一括算出する：
     $$dc_j = \sum_{g=0}^{3} \Big( G^{(g)}_j + \sum_{h=6g}^{6g+5}\sum_{t} p^h_{t,j}\, d\,\text{out\_lat}^h_t \Big),\qquad dkr_{g,j} = \sum_{h=6g}^{6g+5}\sum_t ds^h_{\text{eff}, t, j}\, q^h_{\text{rope},t}$$
     $$d\,\text{ir}_{g,j} = \frac{\langle G^{(g)}_j,\, c_j \rangle + \langle dkr_{g,j},\, kr_{g,j} \rangle}{\text{ir}_{g,j}}$$
   - `inv_rms` は $\text{γ}_{[:64]}$ 乗算・RoPE 回転 **前** の生表現 $(u_{g,j} \in \mathbb{R}^{192}, kr^{\text{raw}}_{g,j} \in \mathbb{R}^{64})$ から計算される（[`k_mla_kv_write:1805, 1817`](../engine/src/qsa27b/qsa27b_kernels.cuh#L1805-L1817)、nope 側の $\gamma$ は `w_kb_f16` に折込済みの為 $u$ には二重適用しない）：
     $$d u_{g,j} = -\frac{\text{ir}_{g,j}^3}{256}\,d\,\text{ir}_{g,j}\;u_{g,j},\qquad d kr^{\text{raw}}_{g,j} = \gamma_{[:64]} \odot R^\top(\theta_j)\,dkr_{g,j} - \frac{\text{ir}_{g,j}^3}{256}\,d\,\text{ir}_{g,j}\;kr^{\text{raw}}_{g,j}$$
   - **2 か所の STE と 3 経路合算**:
     ① `c_raw → Q8_0/Q4_0`（Core pass≥1: **`2P Q8_0 c / FP16 kr`** 添字 `j - split`、Coda L43/L47/L51..63: **`1P Q4_0 c / Q8_0 kr`** 添字 `j`。`TwoPhaseKvDesc` と `<bool TwoPhase>` でテンプレート統一し、トークン単位 `j >= win_start` のみ書戻し）。
     ② [`latent_project:389-399`](../engine/src/qsa27b/qsa27b_engine.cu#L389-L399) の `mla_c_f16 = FP16(c_raw)` に STE を通し、`gemm_wT` で $u = A.w_{\text{uk\_raw\_f16}}\cdot\text{FP16}(c_{\text{raw}})$ 経路を逆転置して合算：
     $$d(c_{\text{raw}, j}) = dc_j + \sum_{g=0}^{3} \big(A.w_{\text{uk\_raw\_f16}}^{(g)}\big)^\top du_{g,j}$$
   - 最後に `d(kr_raw)` → 凍結 `w_kr`（`gemm_wT`）＋ **`B-kr` (`Proj::AttnKRope`) 勾配累積**（`dx`: `gemm_wT`, `dB_kr`: `gemm_tT`）、`d(c_raw)` → 凍結 `w_dkv`（`gemm_wT`, Stage 2 は +LoRA）、$dq_{\text{lat}}$ → `w_kb_f16` 転置（`gemm_wT`）→ $dq_{\text{nope}}$ と $dq_{\text{rope}}$ (RoPE 逆回転) を **`256` 次元全体 RMSNorm 逆伝播**（`k_mla_q_prep_bwd`）に通し、`d_gate` とインターリーブ再結合して `d_qg` → `A.gqa.wq`（`gemm_wT`）+ `Proj::AttnQ`（`dx`: `gemm_wT`, `dA/dB`: `gemm_tT`）へ戻し、`k_rms_bwd(eps=m->eps)` で `dx_in` を出力する（`coda.11` 凍結時も `dx_in` への凍結 LoRA 逆伝播を必ず実行）。

### 5.5 Loop Pass BPTT・Volta 数値安定化・Spill 基準

- **Pass 間 BPTT**: `ω = 0` 固定（`k_loopcd_hidden` の逆伝播不要、`LoopCD` 効果は `ω = 0.15` 推論検証を Gate T2 で実施）。Coda 逆伝播後の `dm_cur` から `pass = T-1` down to `1` で `dm_cur += d(L_L39[pass])` → 16 個の層＋mixer 逆伝播 → `workspace_entry` 逆伝播 → `dm_cur` を前パスへ渡し、`pass = 1` 完了後 Pass 0 へ渡さず停止。
- **CUDA スピル登録**: 新規カーネル実装時は `tools/check_cuda_spills.py`（`tools/cuda_spill_baseline.json`）へ `sm_70` の新カーネルごとの実測 `STACK / LOCAL` 値を登録し、同時に既設の推論バイナリ（`libstrata_qsa27b.a`, `libstrata_qwen35_adapters.a`）のスピル行が不変であることを検証する。

---

## 6. データセット衛生・カリキュラム・所要時間見積

### 6.1 データセット衛生・完全ハッシュ/12-gram リーク遮断・前処理手順（PyTorch 完全ゼロ）

- **実測リーク調査と禁止集合（封印 `test.jsonl.gz` 未開封のまま算出）**:
  `mla_v3` 生成スクリプトは `collect_recall` 決定順序（`recall-eval-8k` → `recall-eval-16k` → `recall-train-8k` → `recall-train-16k-1800`、各文書 `full_doc_hash = sha256(" ".join(text.split()))[:16]` 及び `legacy_doc_hash = sha256(" ".join(text[:4000].split()))[:16]`、`rt8[:800]`/`re8[:8]` スキップ後）から先頭 **440 文書プール** を切り出し、`mla_v3/{train:400, dev:20, test:20}` に分配している。全ファイルのハッシュ照合（`test.jsonl.gz` 自体は完全未開封）により以下が判明した：
  - `mla_v3/train` の recall 400 件のうち **`36` 文書**（`recall-eval-8k` 17 件 ＋ `recall-eval-16k` 19 件、**`val_final` `recall_16k` 全 4/4 行＝2 文書を含む**）が `recall-eval` と完全一致する。
  - `recall-train-8k`（600 文書 / 1,800 行）には `mla_v3/dev` recall **`15/20`（`val_final` `recall_8k` 3/3 件を含む）** および `pool440 \ (train ∪ dev)` により特定される封印 `mla_v3/test` **`18/20`** が混入している。
  - `recall-train-16k-1800`（600 文書 / 1,800 行）には `dev` **`4/20`** および封印 `test` **`2/20`** が混入している（なお `recall-train-16k` 200 文書 / 600 行はこれらすべてとハッシュ一致 0）。
  - 単なる `recall-eval` との 12-gram 5% フィルタだけでは上記完全一致文書（最大 2.9%, `val_final` 3 件 0.0%）を検出・除外できない。

- **厳格除外・固定前処理プロトコル（PyTorch 完全ゼロ）**:
  1. **評価・封印禁止集合の決定**: `collect_recall` の決定順序で `pool440` を再構成し、封印 `test` を一切開かずに `inferred_test = pool440 \ (mla_v3/train_recall ∪ mla_v3/dev_recall)`（厳密に 20 文書）を特定した上で、`full_doc_hash` / `legacy_doc_hash` 双方の禁止集合を定義する：
     $$\mathcal{F}_{\text{ban}} = \text{val\_tune} \cup \text{val\_final} \cup \text{recall-eval-8k} \cup \text{recall-eval-16k} \cup \big(\text{pool}_{440} \setminus \text{mla\_v3/train}_{\text{recall}}\big)$$
  2. **recall テキスト整形規則（非チャット・Step 0b `run_step0b.py:163-166` と 100% 同一）**:
     `recall-*` 生データには回答テキストが存在しない（キー：`doc`, `question`, `fmt`, `answer_pos`, `decoy_pos`, `type`）。チャットテンプレートは **使用せず**、`doc + "\n\nQuestion: " + question + "\nAnswer format: " + fmt + "\nAnswer:"` を Qwen3.8 PyTorch 非依存トークナイザ（`add_special_tokens=False`）で `[:16384]`（Phase 2 / `val_tune` 16K）または `[:8192]`（Phase 1）へ符号化し、**`asst_spans = [[0, N]]`、`eval_start = max(0, N - 1 - 512·k)`** とする。
  3. **完全ハッシュ＋定型文除外 12-gram＋Needle-ID 三重フィルタ（全訓練ソースへ適用）**:
     - **完全ハッシュ除外（P0-2）**:
       - `mla_v3/train` recall 400 件から `recall-eval-{8k,16k}` 一致の **`36` 件除外**（`364` 件）。
       - `recall-train-8k` (`600 → 567` 独立文書 / `1,701` 行、`dev 15 + inferred_test 18` 除外)、`recall-train-16k-1800` (`600 → 594` 独立文書 / `1,782` 行、`dev 4 + inferred_test 2` 除外)、`recall-train-16k` (`200` 独立文書 / `600` 行・重複 0)。※ `mla_v3/train` recall と `recall-train-8k`（300 重複）・`recall-train-16k-1800`（64 重複）を同一ハッシュ空間へ統合する際は **`doc_hash` 単位で重複排除** する（ハッシュ除外後 **ユニーク文書計 `2,961` 件**）。
     - **定型文除外付きトークン 12-gram > 5% フィルタ**:
       - **単位と分母**: 実際の学習トークン ID 列上の **文書ごとユニーク 12-gram 集合**（分母＝訓練文書側のユニーク 12-gram 数）。単純な `val_tune ∪ val_final` 全和集合比較では、recall の共通生成定型文（filler/質問枠）および `code_agent` の共通 system/tool 定義（中央値 `72.7%`）に引っかかり recall と `code_agent` が全滅する。
       - **定型文除去規則**: 参照和集合 `val_tune ∪ val_final`（全 122 件）から、重複排除済みハッシュ浄化訓練文書 2,961 件中 **6 文書以上（`DF > 5`）に現れる定型 12-gram（`31,989` 種）を除去** した **実内容 12-gram 集合（`394,679` 種）** に対して重複率 `> 5%` を判定する（既知 dev 重複 19 文書の含有率は最小 `28%`・中央値 `56%` であり検出力維持、`DF` しきい値 `{3, 5, 10}` に対し全除外件数は `{49, 52, 56}` と安定）。
     - **Needle-ID > 90% 禁止条件**:
       - 正規表現 `\b[a-z][a-z0-9]*[_-][0-9a-f]{6,12}\b` で recall 本文中の entity/needle ID 集合を抽出し、$\mathcal{F}_{\text{ban}}$（`dev` / `inferred_test` / `recall-eval-{8k,16k}`）との包含率 $|A \cap B| / \min(|A|, |B|) > 0.90$ となる文書を除外する（ハッシュも 12-gram もすり抜ける `recall-train-16k` の 2 文書 `1b950736890d3d7f` [dev と 95%] と `066f1e7aaa7a197c` [`inferred_test` と 100%] を確実に排除）。
     - **実測ソース別残数表 & 起動前 assert**（CPU 実測確定値）：

       | 訓練ソース | ハッシュ浄化後 | 12-gram > 5% 除外 | Needle-ID > 90% 除外 | **最終残存数** |
       | --- | ---: | ---: | ---: | ---: |
       | `mla_v3/thinking` | `400` | `0` | `0` | **`400`** |
       | `mla_v3/code_agent` | `400` | `4` | `0` | **`396`** |
       | `mla_v3/ja_sft` | `400` | `0` | `0` | **`400`** |
       | `mla_v3/en_web` | `400` | `0` | `0` | **`400`** |
       | `mla_v3/recall` (`<=8K`) | `364` | `14` | `0` | **`350`** |
       | `recall-train-8k` *(内 300 は `mla_v3` と重複)* | `567` | `22` | `0` | **`545`** |
       | `recall-train-16k-1800` *(内 64 は `mla_v3` と重複)* | `594` | `19` | `0` | **`575`** |
       | `recall-train-16k` *(独立 16K)* | `200` | `7` | `2` | **`191`** |
       | **重複排除後ユニーク合計** | **`2,961`** | **`52`** *(内 `code` 4 + recall 48)* | **`2`** | **`2,907` 独立文書** |

       前処理マニフェストへ全除外リスト・禁止ハッシュ SHA-256・クリーン済み SHA-256 を記録し、起動前チェックで **(a) `train_hashes ∩ forbidden == ∅`、(b) いずれのドメイン・ソースも `残存数 > 0`、(c) Phase 1 各ドメイン `>= 100` 文書・Phase 2 16K 群 `>= 100` 文書** を満たさない場合は即停止（`exit(1)`）する。
  4. **クリーン 3 分割厳守**:
     - **訓練専用**: 上表の浄化済み `2,907` 独立文書（Phase 1: `mla_v3` 浄化 `1,946` 件 ＋ 浄化 `recall-train-8k`；Phase 2: 浄化 `recall-train-16k` `191` ＋ `recall-train-16k-1800` `575` ＋ `thinking`/`code_agent` 等）。
     - **選定・ハイパラ検証専用 (`val_tune`, `98` 件 / `97` 独立文書)**: `mla_v3/dev` 未採用 **`80` 文書** ＋ `recall-eval-16k` の `val_final` 非採用 **残り `18` 独立文書**（各文書先頭質問 1 件、8–16K、Step 0b 同一整形で `eval_start = N - 1025`、**needle ID 一致 0 の完全独立**。※`mla_v3/dev[4]` がこの 18 文書の 1 件と先頭 8K を共有するが両者とも `val_tune` 内に閉じており `val_final`/`train`/`test` とは完全に独立）。
     - **最終ワンショット評価専用 (`val_final`, `24` 件)**: Step 0b 同一 `24` 件（`mla_v3/dev` 20 文書 ＋ `recall-eval-16k[0..3]` 4 件＝**2 独立文書・質問違い 3+1**、**Step 0b `run_step0b.py` 同一の固定 `eval_start` リストを使用**。なお `recall_8k` 3 件は訓練側と同 needle プール内の in-distribution、8–16K 2 文書は needle 非重複のため `ALL FKL` は全 24 件と `recall_8k` 除外 21 件を併記。T0-e 基準確定計測のみ許容し選定・調整には使用せず、本評価は Gate T2 で 1 回のみ実施）。
     - **絶対封印**: `mla_v3/test.jsonl.gz` は設計・前処理・学習・評価の全工程を通じて一切未開封。

### 6.2 可変長窓設計・2 フェーズスケジュール・正直な計算時間見積

- **実データ分布に基づく可変長窓と `win_start` 整列**:
  - `mla_v3/train` 実測ではアシスタント長 513 tok 未満が `code_agent` で `207/400`、`thinking` で `83/400` 存在し、`ja_sft` は `</think>` 相対位置が全件 `-2`（プロンプト内）である。また `n_toks = win_start + W_eff + 1 <= N` が必須。
  - §2.1 (2) に従い **`win_start = eval_start + 512·m`** とし、**`W_eff = floor_mult16(min(512, N - 1 - win_start))`**（`W_eff < 512` は文書末尾最終窓のみ許可、`32 <= W_eff <= 512`）とマスク **`m_t = 1[(win_start + t + 1) ∈ asst_spans]`** を適用する。`</think>` 優先サンプリングは `thinking` / `code_agent` のみチャンク番号 **`m = max(0, floor((think_pos - 1 - eval_start)/512))`** で発動させる。
- **カリキュラム & ハイパラ**:
  - **Phase 1（400 steps, `ctx <= 8192`）**: `thinking` 30% / `code_agent` 25% / 浄化 `recall` (`mla_v3`+`rt8`) 20% / `ja_sft` 15% / `en_web` 10%。連続 `k=1..3` 窓 × 勾配累積 = 約 `4,096` 有効トークン/step。
  - **Phase 2（200 steps, `ctx = 16384`）**: 浄化 `recall-train-{16k, 16k-1800}` 40% (`k=2` 窓) ＋ `thinking` 30% ＋ `code_agent` 20% ＋ 他 10%。
  - **T ブロック切替**: **`35 steps (T=3) → 15 steps (T=2)`** を 12 サイクル（総 600 steps）。各サイクル境界で教師再起動・生徒側の `T` 別メトリクス＋共有勾配コサイン類似度を記録。
  - **AdamW**: `lr = 3e-5`, `beta=(0.9, 0.95)`, `wd = 0.0`, `anchor_lambda = 1e-3`, `grad_clip = 1.0`, `λ_stop = 0.05`, `λ_L39 = 1.0`, 30-step warmup + cosine decay (`min_lr = 3e-6`)。自動チェックポイント＋再開（`θ, m, v, step, RNG, T-block cursor` 全保存）を標準搭載。
- **壁時計時間見積（2×V100 実測スループット基盤）**:
  - 既知実測: `10–16K` prefill ≈ `940 tok/s`（`15K ≈ 16 s`）、採点 Forward+Head ≈ `270 tok/s`（`T=3`）、Backward はリコンピュート＋`dequant_to_f16` 転置＋`lm_head` タイル＋FP32 `gemm_tT`（約 `190 GFLOP/窓`）を含め Forward の約 **`1.5〜2.0×`**。
  - 1 文書あたり `k=1` 窓だけ取ると毎窓 15K prefill が走り **Phase 1 ≈ 60 s/step, Phase 2 ≈ 90–100 s/step（合計 10–15 時間）** になるため、**1 文書から連続 $k = 2〜4$ 窓を取り長い Prefix を共有** させる。
  - **`k = 2〜4` 窓共有時の内訳（`4,096` 有効 tok/step 換算）**: Prefix prefill 均等割 `~8–14 s` ＋ Forward/Head `~15 s` ＋ Backward `~22–28 s` ＋ Teacher 再起動等オーバーヘッド `~2 s` ＝ **`約 45–60 s/step` → 600 steps 全体 約 `7.5〜10 時間`**（1 晩バッチで完結。学習中は毎 step で prefill / fwd+head / bwd / teacher wait の 4 内訳を実測出力）。

---

## 7. リポジトリ構成・TU 所有権・`MODEL_ADDITION_RULES.md` 準拠

現在の [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu#L42-L150) は `Engine` / `Model` / `AttnLayer` を内部に閉じ込め、`qwen35_common_kernels.cuh` も単一 TU 専用、`LoopedPlan` の中間変数も private のため、まず **純粋リファクタ（「コミット 0」）** を先行させてコンパイルと境界・Rule 3/4 を成立させた上で学習コードを追加する。

1. **コミット 0（機能変更 0・純粋分離＋Rule 4 全項目パス確認）**:
   - `engine/src/qsa27b/qsa27b_engine.cu` から型定義と launcher 宣言だけを **`engine/src/qsa27b/qsa27b_engine.cuh`** と **`engine/src/qsa27b/qsa27b_ops.hpp`** へ純粋移動する（すべての `__global__` 実体は元の `qsa27b_kernels.cuh` ← **`qsa27b_engine.cu` 単独 include** に残し、Rule 3「カーネル重複コンパイル禁止」を完全遵守）。
   - **重要**: `check_model_boundaries.py` の `FLAG_LINES["qsa27b"] = 13` は `.cuh` を含めて計上されるため、移動先 `.cuh` と新規 `qsa27b_train*` を含めた合計 `is_mla/is_dense/is_qsa` 行数は **13 行以下** を維持する。
   - [`LoopedPlan`](../engine/src/adapters/looped_adapter.cuh#L144-L176)（`TrainPlan : public LoopedPlan` が継承）に軽量 protected フック `on_layer_in(step_k, lid, pass, x_ptr, y_ptr)` および `on_attn_selected(slot, d_top_blocks, d_n_sel)` を追加し、`TrainPlan` が `cur_step_k_` を追跡する（推論時 `TrainPlan` 未使用時は分岐ゼロ・CUDA Graph ノード数完全不変）。
   - **Rule 4 検証（コミット 0 単独）**: ビルド後、`qwen27b_dense` + `qsa27b (GQA & MLA)` 全バリアントで greedy / cosine similarity / CUDA スピル（既存と完全一致）/ 推論速度（CUDA Graph ノード数含む）を通過させてから次の学習実装へ進む。
2. **学習器コミット（`strata-loop-train` 専用 TU 群）**:
   - `engine/src/qwen35_common/qwen35_bwd.cu` が `engine/src/qwen35_common/qwen35_bwd_kernels.cuh` の **唯一の include 元** となり、ヘッダで `ops::bwd::*`（**`gemm_wT` / `gemm_tT`**、`k_rms_bwd(eps)`、`k_swiglu_bwd`、`k_gdn_wy_*`、`k_conv_bwd`、`k_hybrid_kl_bwd`、`k_adamw_masked`、`k_grad_norm` 等、**モデル識別子ゼロ**）を公開し、独立静的ライブラリ **`strata_qwen35_bwd`** にビルドする（推論 `strata_qwen35_common` には混ぜない）。
   - `engine/src/adapters/looped_train.cuh` / `.cu` で `LoopTrainState`（`TrainPlan`、`eff_train[T]`、GGUF scatter 逆置換、`safetensors` + `.json` 書出）を実装し **`strata_loop_train_adapters`** とする。
   - `engine/src/qsa27b/qsa27b_train.cu` が `engine/src/qsa27b/qsa27b_train_kernels.cuh` の **唯一の include 元** となり、`k_mla_bwd_*` と 2-GPU 学習ドライバを実装して独立実行ファイル **`strata-loop-train`** を生成する（`strata-qsa27b` / `strata-qwen27b` / `strata` へ非リンク）。
   - **Rule 1 遵守＆境界検査回避防止**: `strata-loop-train` 先頭で任意の `cudaMalloc` 前に `strata::classify_model()` を呼び、`ModelVariant::Qwen35QsaMla` でなければ即 `exit(2)` する（Rule 1）。また [`check_model_boundaries.py`](../tools/check_model_boundaries.py#L73-L74) の `NON_FAMILY_EXECUTABLES` へ追加する場合も境界チェックを緩めないよう、**CPU のみで回る境界・往復検証ユニットテスト（`qwen35_bwd` 識別子検査＋`T0-a`＋`load∘save` テスト）を CI スイートへ登録**する。

---

## 8. 段階的検証ゲート（T0-a〜e および T1〜T4）

| Gate | 対象 | 合否基準・実行条件 |
| --- | --- | --- |
| **T0-a** | 全 op 数式（CPU `double` 参照） | 参照 Forward vs 解析 Backward 中心有限差分相対誤差 **`< 1e-6`**、かつ随伴内積 $\|⟨Jv,u⟩-⟨v,J^\top u⟩\|/(\|Jv\|\|u\|) < 10^{-6}$。（`mixer`, `workspace_entry`, `in_proj_{a,b}` `diag(g)`, `k_gdn_wy_*` 含む `dC/C_end`, `MLA dense/sparse` 含む末尾トークン・`ir·scale`, `u/inv_rms`, `Hybrid-KL+Stop-Guard` 全部） |
| **T0-b** | CUDA 逆伝播カーネル vs `double` 参照 ＋ 広指数・`ffn_down`・往復・マスク保護 | **`W ∈ {16, 32, 512}`** ＋ **広指数テスト（`dY` 行スケールが `2^{-30}..2^{-8}` に散在するケースを `gemm_wT` / `gemm_tT` 双方で必須実行）** ＋ **`ffn_down (5120×17408)`** ＋ `--bwd-fp32-gemm`（タイル式検証）：FP32 `gemm_tT` 経路 **`< 1e-4`**、row-scaled `gemm_wT` 経路 **`< 2e-3`**。全 682 テンソルの **テンソル単位形状・dtype・ビット一致** で `load∘save=id` / `save∘load=id`。1 step 更新後 `train_mask == 0` 要素が **ビット不変**。 |
| **T0-c** | 実量子化 Forward 方向微分（`±ε v`） | 各学習グループ（`entry`/`mixer`/`GDN`/`MLA`/`coda`）ごとに方向 $v$ を取り $\varepsilon$ 掃引、量子化プラトー領域での相対誤差 **`1%〜3%` 以内**（STE 整合証明）。 |
| **T0-d** | Forward 一致・`pass_h` 同期・リコンピュート非破壊保証 | **`win_start = eval_start + 512·m`** 条件下で `strata-loop-train` 前方 `logp`/`pass_h`/`S_end` が `--chunk 512` `forward_tokens` / `k_gdn_wy_recur` と **ビット一致**。さらに **`m > 0` かつ `k >= 2` の入力に対しパスごと prefix 読み捨てで受信した `ph_pinned[p]` 全行がオフライン教師 `pass_h` ダンプとビット一致** すること、リコンピュート 1 回後に全 KV / `idx` / `S` / `conv` ハッシュが **不変** であることを検証。 |
| **T0-e** | **学習前ベースライン再計測（メンテナンス窓初回）** | **教師・生徒双方を `--chunk 512`**（`ctx=16384`）で再計測し、① `val_final` 24 件での `C13` / `C14` 確定値、② Stop-Guard 2 母集団（`ℓ^T >= -12` 行・`</think> ±8`）の基準値・行数、③ `val_tune` 98 件（8–16K 18 文書含む）の Step 0 基準値を確定反映（※純粋基準確定のみ・選定利用禁止；現時点では既設 `8081/8082` サーバ保護のため未実施、実行直前に必須）。 |
| **T1** | 1 文書過学習 ＋ **グループ別寄与検証** | `thinking` 文書 1 本で 30 step 回し、`entry` / `mixer` / `core GDN` / `core MLA` / `coda` **単独 ON それぞれ** で FKL・`L39`・`Δlogp` が負方向へ単調低下することを確認（符号誤り・0 勾配の完全排除）。 |
| **T2** | 本学習（Phase 1+2, 600 steps）＆評価 | `val_tune` **98 件**（`8–16K` 18 文書含む）で選定後、`val_final` **24 件**（`8–16K` `n_docs=2, n_items=4`・`val_tune` `n_docs=18` 双方明記、かつ `ALL FKL` は全 24 件と **`recall_8k` 3 件除外 21 件** を併記）で `C13` (`T=3`)・`C14` (`T=2`)・`ω=0.15`・**`n_tok=1` デコード経路**（greedy 一致率＋`Δlogp(</think>)`）を一括測定。§1.2 目標照合。 |
| **T3** | 実運用・DFly2・1M VRAM 検証 | 学習後 ckpt を無改造 `strata-qsa27b` で実行：`1M` VRAM（`T=3/T=2` 空き `≥ 5.0 GiB`）、DFly2（同一長文対で **`≥ 200 rounds`, `Δmean_tau ≥ -0.05`**）、Step 0a 12 問確認。 |
| **T4** | Stage 2 / B5 移行判断 | §1.2 未達時は結果ログに基づき Stage 2（`w_dkv` LoRA）または Phase B5 を起動。 |

# `strata-loop-train`: PyTorch 非使用 ネイティブ CUDA `EC-MLA` + `Stop-Guard` 適応学習設計書 (Rev 2)

> **関連設計・実測ログ**: [LOOPED_MLA_QSA_DESIGN_REVIEW.md](LOOPED_MLA_QSA_DESIGN_REVIEW.md) 第 9〜12 章
>
> **前提コミット**: `feat/qsa27b-looped-v31` (`be0111c`, `a2e3f9a`)
>
> **絶対原則**: PyTorch は評価・学習の全工程で一切使用しない。学習時の前方計算は [`strata-qsa27b`](../engine/src/qsa27b/qsa27b_engine.cu) の `--chunk 512` `SCORE` 経路と同一の CUDA カーネル（`Q4_0` / `Q8_0` / `FP16`・Exact KNorm・QSA Top-512 疎選択 / `kMaxAllBlocksL(2052)` Dense TC・Weight Absorption・`Option 2P-Mixed`・`B-kr`）を使用し、**`--chunk 512` の `SCORE` 経路と同一 GPU 上でビット一致する $G_0 = 0$** を保証する（※同一モデルでも GPU 0 vs GPU 1 間の FP16 丸め床は `FKL = 4.43e-4`、また `T=1` デコード時は `MMVQ Q8_1` / `k_gdn_seq` / Split-K 別経路を通るため、デコードパリティは Gate T2 で別途確認する）。

---

## 1. 背景と完了ゲート（Exit Criteria）

### 1.1 Step 0b（Section 10 / 11）で確定した現状ベースライン

`Option 2P-Mixed`（[`be0111c`](../engine/src/qsa27b/qsa27b_engine.cu)）＋ `B-kr` 厳密 LoRA 移植により、推論側は以下を達成・検証済みである。

- **1M コンテキスト VRAM 余剰（V100-PCIE-32GB）**: `--max-context 1048576 --chunk 512 --mla-2p-gen 65536 --mla-2p-mixed --loop-b-kr` において、`T=3` で KV `8.35 GiB` / 推論後空き `5,405 MiB`（`5.28 GiB`）、`T=2` で KV `8.11 GiB` / 空き `5,733 MiB`（`5.60 GiB`）。
- **G3 パリティ**: `Q4_0/Q8_0` (`G3-A`)・`Q8_0/FP16` (`G3-B`) の 4 文書（全 `eval_start % 4`）で `FKL = 0.000e+00`, `Top-1 = 100.00%`, `L39 max rel_l2 = 0.000e+00`, CUDA Graph ON 64 トークン生成完全一致、`G3-C` 3 ターン `--serve` resume 完全一致。
- **DFly2 スモーク**: `28.30 tok/s`, `mean_tau = 2.000` (`acc = 13/22`), post-dfly2 空き `11.73 GiB`。
- **Step 0b 参考ベースライン（`--max-context 16384 --chunk 1024`, 24 文書 / 28,379 評価トークン, 教師 = 非圧縮 `QSA-GQA Skip ω=0`）**:
  - `C9` (`T=3 1P Q4/Q8`): `ALL FKL = 0.0349`, `8–16K = 0.0596` (`Top-1 84.38%`), Reasoning `Δlogp(</think>) = +0.8544` (`|Δ|=0.9802`), `L39 rel_l2 = 0.1596 / 0.1497 / 0.1590`。
  - `C10` (`T=3 1P Q8/FP16`): `ALL FKL = 0.0315`, `8–16K = 0.0513` (`87.08%`), `Δlogp = +0.8494` (`|Δ|=0.9657`), `L39 = 0.1541 / 0.1443 / 0.1535`。
  - `C13` (`T=3 2P-Mixed + B-kr`): `ALL FKL = 0.0340` (`Top-1 92.52%`), `8–16K = 0.0573` (`84.67%`), `Δlogp = +0.8523` (`|Δ|=0.9767`), `L39 = 0.1596 / 0.1481 / 0.1574`。
  - `C14` (`T=2 2P-Mixed + B-kr`): `ALL FKL = 0.0341` (`Top-1 92.47%`), `8–16K = 0.0570` (`84.79%`), `Δlogp = +0.8384` (`|Δ|=0.9665`), `L39 = 0.1596 / 0.1597`。
  - ※ 上表は `--chunk 1024` 計測値。学習時は `--chunk 512` を使うため、本番メンテナンス窓における **Gate T0-e で `C13` / `C14` を `--chunk 512` で再測定して基準表を更新したうえで** 本学習を開始する。

### 1.2 完了ゲート（Stage 1 目標）

24 文書最終評価（教師 = 同一 `T` 非圧縮 `QSA-GQA Skip ω=0`, 生徒 = `MLA-B4 + 2P-Mixed + B-kr`, `--chunk 512`）および 76 文書選定セット上で以下を目標とする。

| 指標 | 現状 (`C13` / `C14`, chunk=1024) | Stage 1 完了基準 | Stage 2 / B5 移行基準 |
| --- | --- | --- | --- |
| `ALL FKL` (`T=3`, `T=2`) | `0.0340` / `0.0341` | **`< 0.025`**（必須 `< 0.030`） | `≥ 0.030` 残存時 |
| `8–16K FKL` / `Top-1` | `0.0573` (`84.67%`) / `0.0570` (`84.79%`) | **`< 0.035`** / **`≥ 89%`** | `< 0.030` 未達なら §3.4 評価 |
| `Δlogp(</think>)`（全行 / マスク内 / `±8`） | `+0.8523` (`|Δ|=0.9767`) | **`|Δlogp| ≤ 0.15`**（`|Δ| ≤ 0.35`, EOS 非劣化） | — |
| `L39 rel_l2`（`P0 → P1 → P2` / `P0 → P1`） | `0.1596 → 0.1481 → 0.1574` | **単調収縮 `P2 < P1 < P0` かつ `P2 ≤ 0.12`** | — |
| `T=1` デコード経路（greedy & Δlogp） | 別カーネル経路 (`MMVQ` / `k_gdn_seq`) | 対教師 greedy 一致 & `</think>` 維持 | — |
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
|                  /dev/shm/lt_ph_<pid>.fifo <toks...>                    |
|   出力順序 (`qwen35_trunk.cu:1307-1357` 準拠):                           |
|     (1) `lt_lp` へ `B <= kMaxVerify(8)` 行単位で FP32 logp を書込→close |
|     (2) `lt_ph` へ hdr[4]={kPassHMagic, T_blk, n_scored, 5120} + pass_h |
+-------------------------------------------------------------------------+
                        │ (Linux pipe buffer, F_SETPIPE_SZ = 1 MiB)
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
2. **`Multi-Pass Prefix` と連続 $k$ 窓学習（Stop-Guard 分布一致＋高速化）**:
   - もし全 `[0..win_start)` を `single_pass_prefill` すると、`<think>` 本文（`thinking` の `</think>` は `asst_start` から中央値 `574` tok 後）まで `single_pass`（LoRA なし・Pass 0 KV）のまま教師・実運用とズレる。
   - よって訓練時も評価・実運用に一致させ、**`eval_start = asst_spans[0][0]`**（`recall`/`en_web` は後半疎領域開始位置または `0`）とし：
     1. `[0..eval_start)` は教師・生徒とも `single_pass_prefill`（512 tok チャンク、`attn_copy_range` により `two_phase_split = floor(eval_start/4)*4` 設定、LoRA 不使用 → **prefix `[0..eval_start)` に対する勾配は厳密に 0**）。
     2. `[eval_start..win_start)` は教師・生徒とも **multi-pass no-grad チャンク（512 tok ずつ）** で前進し、Gen バンク（Core Pass ≥ 1 `Q8_0/FP16`・GDN 状態・LoRA）を実運用どおりに更新する（これを明示的に **Truncated BPTT over active window $W_{\text{eff}}$** と位置づける）。
     3. Active 窓 `[win_start..win_start+W_eff)` では、**Prefix から 1 文書あたり連続 $k \in \{1..4\}$ 窓**（例：`thinking_l` は `asst_start` から 2–3 窓、`recall-train-16k` は末尾 2 窓）を取り、先頭 `15K` プリフィルの計算コストを複数窓で償却する。
     4. `--mla-2p-gen 8192` とし、各文書で `(win_start + W_eff) - two_phase_split <= 8192` を満たさないものは採用前チェックで弾く（[`latent_project`](../engine/src/qsa27b/qsa27b_engine.cu#L404-L408) の容量超過 `exit(1)` を防ぐ）。
3. **FIFO デッドロック完全回避・エラー時ハング根絶プロトコル**:
   - **拡張子規約**: FIFO パスは両方とも必ず `.fifo` を付ける（`/dev/shm/lt_lp_<pid>.fifo`, `/dev/shm/lt_ph_<pid>.fifo`）。（`open_eval_write` は存在しないパスに通常ファイルを作成するため、作成確認を事前 assert する）。
   - **パイプバッファ拡張**: `mkfifo` 直後に `O_RDONLY | O_NONBLOCK` で両 FIFO の読み口を開き、`fcntl(fd, F_SETPIPE_SZ, 1048576)` で 1 MiB へ拡張する。`SIGPIPE` はプロセス起動時に無視設定。
   - **`poll()` 監視スレッド**: 独立リーダスレッドは 教師プロセス `stdout` と `lt_lp.fifo`・`lt_ph.fifo` を `poll()` で同時に監視する（教師終了や `ERR ...` や `timeout_ms=60000` 検出時は即エラー返却し、`O_RDONLY` 開設待ちによる永久停止を起こさない）。
   - **整合性 Assert**: 受信した `logp` 総バイト数 `== n_scored_t * V * sizeof(float)`、`hdr == {kPassHMagic, T_blk, n_scored_t, 5120}`、および `stdout` 上の `EVDONE <n_scored_t> ...` をすべて確認してから採用する。また `TEACH` へ送る位置数は `n_scored_t = n_toks - 1 - eval_start` であり、Active 窓が `eval_start` より後の場合は、`lt_lp`/`lt_ph` から `[0 .. win_start - eval_start)` 部分を読み捨て、当該窓 `[win_start - eval_start .. win_start - eval_start + W_eff)` だけを `cudaMemcpyAsync`（pinned host 経由）へ取り込む。

### 2.2 GPU 1 VRAM 完全バジェット（`V100-32GB`, `ctx=16384`, `W=512`, `T=3`）

| 項目 | 詳細内訳 | 容量 |
| --- | --- | ---: |
| 凍結バックボーン（64 層 + lm_head + norms） | `Q4_K_M-Q8W`（モデル＋常駐表現） | `~17,900 MiB` |
| `Engine` 既存常駐作業域＋`Gemm` scratch | `gemm.scratch()` (`170.0 MiB`) ＋ `mla_tc_*` / `attn_s_f32` (`24×512×2052×4 = 96 MiB`) / `attn_p_f16` (`48 MiB`) / GDN/FFN バッファ | `~420 MiB` |
| `2P-Mixed` KV + Indexer | Base `ctx=16384 Q4/Q8` + Gen `2p_gen=8192 Q8/FP16` | `~620 MiB` |
| 学習重み＋Optimizer＋`θ_init` | Master F32 (`240 MiB`) + Run F16 (`120 MiB`) + Grad F32 (`240 MiB`) + AdamW `m,v` F32 (`480 MiB`) + `θ_init` F32 (`240 MiB`) ＋ `T` 別 `alpha_eff/beta_eff` (`T=3` `42` スロット + `T=2` `30` スロット 計約 `90 MiB`) | `~1,410 MiB` |
| 層境界チェックポイント（**FP32**） | Core `xv` `32` 面 + Coda `x+y` `24` 面 + `anchor/m_prev` = `60` 面 × `512×5120×4 B` (`600 MiB`) + GDN `S_pre/conv_pre` **42 スロット分** (`12×2 + 18`, 各 `1.62 MiB` = `68 MiB`) + `top_blocks` / `n_sel` (`~16 MiB`) ＋ (`--l51-anchor-w` 時 `h51/55/59` `30 MiB`) | `~714 MiB` |
| 単層リコンピュート＋Backward 作業域 | **GDN `S_chk` FP32 (`32×128×48×128×4 B`) = `96 MiB`**, 4-tile 部分和縮約 (`~12 MiB`), **MLA `p_win/ds_win [24,512,512]` FP32 (`48 MiB`)**, `d_out/dq/dc/dkr/du` (`~40 MiB`), scratch GDN `S_tmp/conv_tmp`, single-layer act | `~260 MiB` |
| Logits / Loss 作業域（GPU 1 上） | Student `logits [W, 248320]` FP32 (`485 MiB`) + pinned 経由 H2D `teacher_lp` 再利用バッファ (`485 MiB`)＋ `teacher_ph` (`15 MiB`) | `~985 MiB` |
| CUDA Context / cuBLAS ワークスペース | — | `~380 MiB` |
| **合計 / 32,768 MiB** | （起動時に全項目の実確保バイトと `cudaMemGetInfo` を 1 行ずつログ検証） | **`~22.16 GiB`（`22,689 MiB`, 余剰 `~9.84 GiB`）** |

*(※ Forward と Backward は同一ストリーム `eng.st` 上で直列実行し、`gemm.scratch()` を使用する Backward 呼び出し間に Forward の `apply` を挟まない設計とするため、170 MiB スクラッチの競合はゼロ。)*

---

## 3. 学習パラメータと `ckpt_200.safetensors` 完全互換仕様

[ckpt_200.safetensors](file:///home/ryu/.cache/huggingface/hub/models--sliderforthewin--Looped-Qwen3.8-27B/snapshots/121768407da1c98dc883dc5b2390cfaa06d234a3/v3.1/ckpt_200.safetensors) の全 **682 テンソル / 全 F32 / `__metadata__` 無し / `62,853,632` パラメータ** の実測内訳：

| グループ | 実測層内訳 | 要素数 | Stage 1 学習マスク・扱い |
| --- | --- | ---: | --- |
| `workspace_entry` | `norm_s/a`, `entry_{a,b}`, `g_state_{base,pass,rem}`, `g_mix_{base,pass,rem}` | `2,129,920` | `*_pass`/`*_rem` の `[0, 1]` スロットのみ学習、`[2..6]` はマスク外凍結 |
| `core_steps.mixer` (16 層) | `core_steps.{0..15}.mixer.{norm,mix_{a,b},gamma*,dkappa*}` | `23,511,040` | 同上 (`[0, 1]` のみ学習、`[2..6]` は凍結) |
| `core_steps.layer` (GDN 12 層) | `L24,25,26,28,29,30,32,33,34,36,37,38` (`in_proj_{qkv,a,b}`, `out_proj`, `mlp.{up,down}`) | `15,763,200` | 全 LoRA 学習、`{pass,rem}_delta` は `[0, 1]` のみ学習 |
| `core_steps.layer` (MLA 4 層) | `L27,31,35,39` (`q/k/v/o_proj`, `mlp.{up,down}`) | `5,510,400` | `q,o,mlp` 学習、`k_proj.lora_b` は各 head 先頭 64 行（`B-kr`）のみ学習・残り 192 行 (`k_nope`) と `v_proj.*` はマスク外完全凍結 |
| `coda` (`L40..L50`, 11 層) | **GDN 9 層 (`0,1,2,4,5,6,8,9,10`) + MLA 2 層 (`L43, L47`)** | `14,562,816` | GDN+MLA(`q,o,B-kr`)+MLP 学習、`v_proj`/`k_nope` 完全凍結 |
| `coda.11` (`L51` MLA 層) | `self_attn` (`655,360`) + `mlp` (`720,896`) | `1,376,256` | **Stage 1 は `coda.11` 全体を完全凍結**（DFly2 ペア層 `L51` 保護） |
| **合計** | **全 682 テンソル**（実学習対象 **`59,057,408` 要素**、凍結/未使用 `3,796,224` 要素） | **`62,853,632`** | **WD=0 + 行単位 `train_mask` により凍結/未使用要素は 1 bit も動かない** |

- **Sidecar JSON**: [`looped_adapter.cu:609-617`](../engine/src/adapters/looped_adapter.cu#L609-L617) は `<ckpt>.json` を自動読込するため、保存時は `ckpt.safetensors` と同時に `ckpt.json`（`{"core_start": 24, "core_end": 40, "lora_alpha": 32.0, "coda_lora_layers": 12, "T_max": 4, "num_passes": 4}`）を出力する。
- **`coda.11` (`L51`) 完全凍結＋DFly2 上流シフト対策**: `kDfly2PairedLayers = 3`（`L51, L55, L59`）のうち `coda.11` は attention も MLP も全凍結し、`L40..L50` からの入力変化に対しては `--l51-anchor-w`（学習前 `θ_init` で事前 no-grad forward した学生自身の `h51/h55/h59` への相対 MSE。有効時は窓ごとに事前 forward 1 回分のコスト増）および Gate T3（同一プロンプト対 `>= 200 rounds`, `Δmean_tau >= -0.05`）で検証する。

### 3.1 `workspace_entry`・`cross_pass_mixer`・`delta`・`alpha/beta`・`B-kr` の厳密式（P0-1 / §3.2 対応）

1. **`cross_pass_mixer` の Forward / 随伴（[`looped_adapter.cu:399-410, 1173-1197`](../engine/src/adapters/looped_adapter.cu#L399-L410)）**:
   $$\text{xv} = x + y_{\text{add}}\;(i>0\text{、}i=0\text{ は }x),\quad \hat s = \mathrm{RMSNorm}(m_{\text{prev}};\,\text{norm},\,\epsilon{=}10^{-5}),\quad \delta = B(A\hat s),\quad x' = (1 + dk)\odot \text{xv} + g\odot \delta$$
   随伴（層入力勾配 $dx'$ と前パス保存値 $m_{\text{prev}}$、mixer 前チェックポイント $\text{xv}$ から）：
   - $dxv = (1 + dk)\odot dx'$ → **直前層残差 $dx$ と $dy_{\text{add}}$ ($i>0$) の両方へ同一値 $dxv$ を流す**
   - $d(dk) \mathrel{+}= \sum_t dx' \odot \text{xv},\quad d(g) \mathrel{+}= \sum_t dx' \odot \delta,\quad d\delta = g \odot dx'$
   - $dB \mathrel{+}= d\delta^\top (A\hat s),\quad dz = B^\top d\delta,\quad dA \mathrel{+}= dz^\top \hat s,\quad d\hat s = A^\top dz$
   - `RMSNorm` 随伴（$r = (\tfrac{1}{N}\sum m_{\text{prev},j}^2 + 10^{-5})^{-1/2}$）：
     $$dm_{\text{prev},j} \mathrel{+}= r\,w_j d\hat s_j - \frac{r^3 m_{\text{prev},j}}{N}\sum_{k=0}^{N-1} d\hat s_k w_k m_{\text{prev},k},\quad dw_j \mathrel{+}= \sum_t d\hat s_j \, m_{\text{prev},j} \, r$$

2. **`workspace_entry` の Forward / 随伴（[`looped_adapter.cu:256-297, 384-397`](../engine/src/adapters/looped_adapter.cu#L256-L297)）**:
   $$n_s = \mathrm{RMSNorm}(m_{\text{prev}};\,w_s,\,10^{-5}),\quad n_a = \mathrm{RMSNorm}(\text{anchor};\,w_a,\,10^{-5}),\quad \rho = \tfrac{1}{N}\|n_s\|_2^2 + 10^{-6}$$
   $$R_a = \sqrt{\tfrac{1}{N}\|\text{anchor}\|_2^2 + 10^{-6}},\quad \kappa = \frac{R_a}{\sqrt{\rho}},\quad \hat s_h = \kappa n_s,\quad \text{cat} = [n_s,\,n_a],\quad \delta = B_e(A_e\,\text{cat}),\quad \text{out} = a + g_s\odot(\hat s_h - a) + g_m\odot\delta$$
   where $g_s = \tanh(u_s)$, $u_s = g_{s,\text{base}} + g_{s,\text{pass}}[p_i] + g_{s,\text{rem}}[r_i]$。
   随伴（Pass 入口 `i=0` の逆伝播 $d_{\text{out}}$ より、anchor は凍結のため $d_{\text{anchor}}$ 不要）：
   - $dg_s \mathrel{+}= (1 - g_s^2)\odot \sum_t d_{\text{out}}\odot(\hat s_h - a)$（`base/pass[p_i]/rem[r_i]` 各々へ加算）
   - $dg_m \mathrel{+}= \sum_t d_{\text{out}}\odot\delta,\quad d\delta = g_m\odot d_{\text{out}}$
   - $dB_e, dA_e$ 累積後、$d_{\text{cat}} = A_e^\top dz$ を $d n_s^{(\text{cat})} = d_{\text{cat},[0,N)}$ と $d n_a = d_{\text{cat},[N,2N)}$ に分割
   - $d\hat s_h = g_s \odot d_{\text{out}}$、両経路の合算：$dn_{s,j} = \kappa\, d\hat s_{h,j} - \frac{\kappa\,n_{s,j}}{N\rho}\sum_k d\hat s_{h,k} n_{s,k} + d n_{s,j}^{(\text{cat})}$
   - $dn_s$ を `norm_s` の RMS 随伴（`eps=1e-5`）へ通して $dm_{\text{prev}}$ と $dw_s$ を得、$dn_a$ を `norm_a` RMS 随伴へ通して $dw_a$ を得る（anchor は凍結のため $da$ 破棄）。

3. **`pass_delta` / `rem_delta` & `alpha_eff` / `beta_eff` & `B-kr` 逆伝播**:
   - コアゲート $g_{p_{\text{slot}}}[k] = \frac{\alpha}{r}(1 + \text{pd}[p_i,k] + \text{rd}[r_i,k])$（$p_i=\min(p_{\text{slot}}, \text{max\_slot})$, $r_i=\min(T-1-\text{pass}, \text{max\_slot})$）：$d(\text{pd}[p_i,k]),\, d(\text{rd}[r_i,k]) \mathrel{+}= \frac{\alpha}{r} dg_{p_{\text{slot}}}[k]$。`coda_loras` は実装上パス非依存（`p_slot = 0`, $g = \alpha/r$ 固定）。
   - GDN `in_proj_{a,b}`：`eff[T][p_slot]` をステップ更新直後に `k_fold_lora_f16_to_f32` で生成し、Backward で得た `d_eff [48, 5120]` (`0.98 MB`) から `dB += d_eff @ A^T`, `dA += (diag(g) B^T) @ d_eff`, `dg[k] += <B[:,k], d_eff @ A[k,:]^T>` へ連鎖律展開する。
   - MLA `B-kr`：`kr_delta` の勾配より得た `d(B_kr) [4×64, 16]` を `k_proj.lora_b` の各ヘッド先頭 `64` 行にのみ加算（下位 192 行 `k_nope` は `train_mask=0`）。

### 3.2 GGUF ヘッド順列 (`PERM_*`) の非対合性と往復互換

[`looped_adapter.cu:658-693`](../engine/src/adapters/looped_adapter.cu#L658-L693) の `perm_v[i] = (i % HK) * v_per_k + (i / HK)`（`HK=16, v_per_k=3`）は **`perm(1)=3, perm(3)=9` であり対合（involution）ではない**。
- **正しい逆置換**: ロード時は `dst[i] = src[perm_v[i]]`（gather）であるため、保存時は **`dst[perm_v[i]] = src[i]`（scatter）** で逆変換する。
- GPU 上の学習用マスタテンソルは GGUF 順列状態のまま計算・更新し、`safetensors` 書出時にホスト上で `PERM_ROWS_HV`・`PERM_ROWS_GDN_QKV`・`PERM_COLS_GDN_OUT` の厳密 scatter 逆置換を適用する（Gate T0-b でランダム行列および `ckpt_200` に対し `load∘save = id` と `save∘load = id` の両方向を検証）。

### 3.3 Stage 2 拡張（Stage 1 未達時の分岐）

Gate T2（24 文書、`--chunk 512`）で `ALL FKL ≥ 0.030` または `8–16K FKL ≥ 0.035` の場合は：
1. **Stage 2 (`w_dkv` LoRA, `~0.6M` パラメータ)**: `L27,31,35,39,43,47`（`L51` 除く）の `w_dkv` に `r=16` LoRA を追加（[`looped_adapter.cu:969`](../engine/src/adapters/looped_adapter.cu#L969) の未消費テンソルエラー対策として `--loop-ec-mla` 対応を追加）。
2. **Phase B5**: プロンプト共有 `Q4/Q8` 誤差の物理回復が必要な場合、疎選択＋マルチパス共分散による `U_0` 更新＋残差基底 $U_{\text{err}}$ へ進む。

---

## 4. 損失関数と勾配数式（正規化・マスキング・Stop-Guard）

位置 $t \in [0, W_{\text{eff}})$ の有効損失トークンマスク $m_t \in \{0, 1\}$（`asst_spans` 内かつ $t$ が有効範囲、`Σ_accum m_t` は勾配累積 8 窓合算で正規化）に対し：

1. **全語彙ハイブリッド蒸留 (`k_hybrid_kl_bwd`, ブロック内縮約 FP64)**:
   - `k_eval_kl_f32`（[`qwen35_common_kernels.cuh:1389-1435`](../engine/src/qwen35_common/qwen35_common_kernels.cuh#L1389-L1435)）と同じ FP64 ブロック縮約＋数値安定 LogSoftmax で $\text{RKL}_t = \sum_v p^S_t[v](\ell^S_t[v] - \ell^T_t[v])$ と FKL を算出。
   - 勾配（`k_hybrid_kl_bwd` 内で全 248,320 要素一括計算、デバッグ時 $|\sum_v dz_v| < 10^{-5}$ アサート）：
     $$dz_{\text{kl}, t}[v] = \frac{m_t}{M_{\text{norm}}} \Big[ 0.8\,(p^S_t[v] - \exp(\ell^T_t[v])) + 0.2\,p^S_t[v]\big((\ell^S_t[v] - \ell^T_t[v]) - \text{RKL}_t\big) \Big]$$
2. **確率加重型非対称 Stop-Guard（P1-14 対応）**:
   - **教師基準の統一**: 本設計（および 第 12 章）では Step 0b / Section 11 の主指標と揃え、**同一 `T` の非圧縮 `QSA-GQA (ω=0)` 教師**を正準ターゲットとする（Section 10.4 記載の `T=1` 参照案ではなく、同一 `T` 教師なら全構成で整合する）。
   - **確率依存 Ramp 重み**: 全トークン均等重みで KL 勾配を圧倒するのを防ぐため、`k ∈ {248069 (</think>), 248046, 248044}` に対し教師対数確率依存の重み
     $$w^{\text{stop}}_{t,k} = \mathrm{clip}\!\left(\frac{\ell^T_t[k] + 12}{8},\, 0,\, 1\right)$$
     （`</think>` が確率 `e^-4` 以上で最大 `1.0`、`e^-12` 以下で `0.0`、あるいは全採点行での正バイアス抑制のため下限 `0.02` も実験オプション保持）を導入し、`Δ = ℓ^S_t[k] - ℓ^T_t[k]` に以下を適用する：
     - `k = 248069`: $g_k = \lambda_{\text{stop}}\frac{m_t w^{\text{stop}}_{t,k}}{M_{\text{norm}}}\big(\mathrm{huber}'_{0.1}(\Delta) + \max(0, \Delta)\big)$（初期 $\lambda_{\text{stop}} = 0.05$、毎ステップ $\|dz_{\text{stop}}\|/\|dz_{\text{kl}}\|$ を計測し上限 `0.5` を超える場合は動的スケーリング）。
     - EOS (`248046, 248044`): 対称 `0.25 × huber'_{0.1}(Δ)` で思考長大化・EOS 遅延を防止。
   - **ロジット変換**: `k_hybrid_kl_bwd` 内部で直接 $dz_t[k] \mathrel{+}= g_k,\; dz_t[v] \mathrel{-}= \big(\sum_{k'} g_{k'}\big) p^S_t[v]$ を合算しゼロ和を保つ。評価時は全 248,320 logp から **「全採点行平均」「マスク内平均」「`</think>` 出現 ±8 トークン平均」「EOS 2 種平均」** をすべて計算し、教師評価側（`eval_teach` で `logp` は既に出力済み）に依存せず集計する。
3. **Core 出口 (`L39`) パス収縮 MSE（$\sum_p w_p = 1.0$ 正規化）**:
   $$\mathcal{L}_{\text{L39}} = \frac{1}{M_{\text{norm}}}\sum_{t=0}^{W_{\text{eff}}-1} m_t \sum_{p=1}^{T-1} w_p \frac{\|m^S_{p,t} - m^T_{p,t}\|_2^2}{\|m^T_{p,t}\|_2^2 + \epsilon}$$
   重みは正規化し、**`T=3`: $w_1 = 2/7,\; w_2 = 5/7$、`T=2`: $w_1 = 1.0$** とする（`T=3` と `T=2` の総和一致で共有パラメータへの勾配スケール差 `40%` を解消）。また、massive activation 分母飽和の比較評価用に RMSNorm 後空間 `m̂` での MSE も副診断ログへ記録する。
4. **Decoupled Anchor 正則化（`WD = 0`）**:
   - `weight_decay = 0.0` とし、`train_mask == 1` の要素に限り AdamW ステップ末尾で $\theta \leftarrow \theta - \text{lr}\cdot \lambda_{\text{anchor}} (\theta - \theta_{\text{init}})$（$\lambda_{\text{anchor}} = 10^{-3}$）を直接適用する。マスク外・未使用要素には `grad / m / v / param` のいずれにも一切書き込まない。

---

## 5. CUDA Backward カーネル詳細設計（全実走経路網羅）

### 5.1 凍結量子化 GEMM 転置 (`ops::bwd::gemm_wT`) と Student `mm_head` Forward

- **Student Head Forward（`eval_score` / 推論と完全一致）**:
  `W_eff` 全体を `run_eval_loop` と同じく **`for off = 0; off < W_eff; off += kMaxVerify`**（`TrunkEngine::kMaxVerify = 8`）で回し、`k_rms` → `mm_head(m->lm_head, ...)` を実行して `logits [W_eff, V]`（FP32）を得る（これにより `mm_head` が使う `T <= 8` Q8_1/HMMA 経路と完全に一致する）。`k_hybrid_kl_bwd` で `dz [W_eff, V]`（または 128 行チャンクずつ生成・消化）を算出する。
- **Row-Scaled FP16 HMMA Backward (`ops::bwd::gemm_wT`)（P0-4 対応）**:
  `cublasGemmEx(CUBLAS_COMPUTE_32F)` は A/B 同型が必須であり、かつ `dz`（`1e-6〜1e-9`）の単純 FP16 化は FP16 サブノーマル付近で壊滅的にアンダーフローする。よって全 Backward GEMM は以下を共通ランチャとする：
  1. `k_row_pow2_scale_f16(src_f32, dst_f16, e_pow2, R, K)`: 各行 $t$ の最大絶対値を求め 2 べき指数 $e_t \in [-126, 15]$ を選び、全要素に $2^{-e_t}$ を乗じて `[0.5, 1.0)` へ収めて `__half` 化（2 のべき乗倍のため仮数ビット損失ゼロ・高速）。
  2. `Gemm::dequant_to_f16(w.type, w.d, scratch, n_out, n_in)` で展開した重み（すべて `F16`）と `cublasGemmEx(OP_N, OP_N, ..., CUBLAS_COMPUTE_32F)` で **FP32 出力** (`tmp_out_f32`) を得る（`LoRA dA/dB`・`mix_a/mix_b` も同様に `k_row_pow2_scale_f16` 経由で HMMA → FP32 出力へ戻す）。
  3. `k_row_pow2_unscale_accum(tmp_out_f32, e_pow2, dst_f32, beta, rows, cols)`: 行ごとに $2^{e_t}$ を掛けて（`beta==1` なら加算）正規 FP32 勾配へ戻す。
  4. **FP32×FP32 切替・`lm_head` タイル**: Massive activation 行などダイナミックレンジが極めて広い箇所用（および T0-b 比較用）に `cublasSgemm`（`--bwd-fp32-gemm`）を備え、`gemm.scratch()` (`170 MiB`) へ FP32 展開する際はタイル行数を半分（`R_tile_f32 = 8192`）にする。FP16 経路の **`lm_head`（`[248320, 5120]`）は `R_tile = 16,384` 行ずつ 16 タイル** で `dY [16384]` のスライスに対して HMMA（Q8_1 活性化量子化自体は STE 透過）を行い、`tmp_out_f32` から `k_row_pow2_unscale_accum` で `dh [W_eff, 5120]` へ安全に加算する。

### 5.2 チェックポイント（FP32）と非破壊単層リコンピュート

[`LoopedPlan::run_layers`](../engine/src/adapters/looped_adapter.cu#L1199-L1251) および `TrainPlan : PassPlan` の `on_layer_in` / `on_attn_selected` フックにより、Core `2×16=32` ステップ + Coda `24` 層の全 56 ステップについて **FP32** で境界値を保存する（FP16 保存による >65504 inf 化と `top_blocks` 非整合を防止）：
- **保存項目**: Core 各層＝**mixer 前 `xv`（`x + y_add`）FP32** + パス入口 `m_prev` FP32（各パス 1 面）＋ `anchor` FP32（1 面）；Coda 各層＝**`x + y`（融合残差適用済み状態）FP32**（`l == ce` は `y=0`）。GDN 42 層分は入口 `S_pre [128,48,128] BF16`・`conv_pre [10240,3] FP32`、MLA 14 層分は `on_attn_selected` フック経由で退避した `top_blocks [W_eff, 512]` と `n_sel [W_eff]`。
- **非破壊リコンピュート**: Backward で層 $k$ を展開する際、GDN は保存 `S_pre/conv_pre` を共有作業スロット `S_tmp/conv_tmp` へ複製してから Forward を再実行し（本番の KV・状態スロットを絶対に変えない）、MLA は **`latent_project_recompute`**（`c_raw, kr_raw, u_f32` のみを計算し **`c_kv/k_rope/inv_rms/idx_*` へ一切書き込まない**）を呼ぶ（Gate T0-d でリコンピュート後の KV/`idx`/`S`/`conv` ハッシュ不変を assert）。

### 5.3 GDN WY チャンク Backward（実走経路 `k_gdn_wy_*` 完全一致、P0-3 対応）

`W_eff` は 16 の倍数（`>= 32`, `> gemm_t = 8`）に丸めるため、Forward は常に `k_conv_prefill` → `k_gdn_wy_prep` → `k_gdn_wy_recur`（S を **`sm_S_f32` FP32** で全チャンク通し維持し最終のみ BF16 書込）→ `k_gdn_rmsnorm_gate` を走る。Backward も **100% 同一の Chunk-WY 計算グラフ** を逆に辿る：

1. **リコンピュート時保存**:
   - `k_gdn_wy_recur_ckpt`（Forward と数値演算完全同一・各チャンク入口の `S_chk[chk, 128, HV, 128]` を **FP32** で書出すのみ追加：`32×128×48×128×4 = 100.7 MB`、`S_end` と `gdn_oraw` が `k_gdn_wy_recur` とビット一致することを Gate T0-d で検証）により、`W, U, Q_sc, K_sc, L, G_end` と `S_chk [n_chunks]` を保持。
2. **出力 LoRA & NormGate (`k_gdn_rmsnorm_gate_bwd`)**:
   - `d_y` → `ssm_out` (`gemm_wT`) + `GdnOut` LoRA 勾配 → `k_gdn_rmsnorm_gate_bwd`（`eps = m->eps`, `1/sqrt(mean(o_raw^2)+eps)` 連鎖微分＋`d_silu(z)` 微分）→ `dO_raw [n_chunks, 16, 48, 128]` と `dz`（→ `zg` 経由で `dh`）。
3. **WY チャンク逆伝播 (`k_gdn_wy_recur_bwd`, `dim3(HV=48, 4)` ブロック, `32` 列タイル並列・atomic ゼロ)**:
   - チャンク `chk = n_chunks - 1` down to `0` につき、入口状態 $S = S_{\text{chk}}[\text{chk}]$、$\Delta = U - W S$、下三角行列 $L$ ($16\times 16$)・スケール $\alpha_0 = \frac{1}{\sqrt{128}}$ に対し（[`qwen35_common_kernels.cuh:610-700`](../engine/src/qwen35_common/qwen35_common_kernels.cuh#L610-L700) の $O = \alpha_0(Q_{sc} S + L\Delta), \; S_{\text{end}} = g_{\text{end}} S + K_{sc}^\top \Delta$ より）：
     $$d\Delta = \alpha_0\, L^\top dO + K_{sc}\, dS_{\text{end}}, \qquad dS = g_{\text{end}}\, dS_{\text{end}} + \alpha_0\, Q_{sc}^\top dO - W^\top d\Delta$$
     $$dU = d\Delta,\quad dW = -d\Delta\,S^\top,\quad dQ_{sc} = \alpha_0\, dO\,S^\top,\quad dK_{sc} = \Delta\,dS_{\text{end}}^\top,\quad dL = \alpha_0\, dO\,\Delta^\top,\quad dg_{\text{end}} = \langle dS_{\text{end}}, S\rangle$$
   - `32` 列タイル `4` 本からの内積部分和（`dL` と `dg_end`）は専用 `[HV, 4, ...]` 決定論的縮約バッファへ出力して合算する（atomic ゼロでビット再現性保証。`dS_end` は次チャンクで `dS` へ引継ぎ、窓先頭で破棄。BF16 状態丸めは STE）。
4. **`k_gdn_wy_prep_bwd`（`HV=48` × `n_chunks`, 16×16 行列を SMEM で厳密展開）**:
   - 下三角逆行列 $M = (I + A)^{-1}$ の恒等式 $(I+A)M=I$ より **ループなしの閉形式随伴**：
     $$dM_{i,j} = \sum_{d=0}^{127} \Big( dW_{i,d} \, \beta_j e^{C_j} k_{j,d} + dU_{i,d} \, \beta_j v_{j,d} \Big)\;(j \le i),\qquad dA = \mathrm{strict\_lower}\!\left(-M^\top \, dM \, M^\top\right)$$
   - `dW, dU, dQ_sc, dK_sc, dL, dA, dg_end` から $dq, dk, dv$ ($16\times 128$)、$d\beta$ ($16$)、累積対数減衰勾配 $dC$ ($16$) → 逆累積和 $d(\text{gate}_{t_0+i}) = \sum_{m=i}^{15} dC_m$ を算出。
   - **GQA V-to-QK 集約**: `h_v = 48`, `h_k = 16`（`qh = head % 16`）のため、各 `qh` に対する 3 個の V ヘッド（`head ∈ {qh, qh+16, qh+32}`）の `dq`, `dk` を決定論的バッファで加算して `d(hc_b) [W_eff, 10240]` とする。
5. **Conv1d + SiLU + QK L2-Norm & `alpha`/`beta`/`qkv` 逆伝播**:
   - `k_conv_bwd`: 因果 4-tap `conv`（窓内の前 3 トークン `conv_pre` は凍結済みまたは前チャンク由来なので窓内 `[0..W_eff)` の `d_qkv` のみ出力）→ `L2-norm`（2*HK ヘッド）＋ `SiLU'` 逆伝播。
   - `k_gdn_gb_bwd` (`d_gate, d_beta` + `L.dt, L.ssm_a` ヤコビアン → `alpha_eff/beta_eff` の `gemm_wT` ＋ §3.1 (3) `d_eff → dA, dB, dg`)、および `qkv`/`zg`（`gemm_wT` + `GdnQkv` LoRA）を合算し `k_rms_bwd(eps=m->eps)` を経て `dx_in` へ返す。

### 5.4 Sparse + Dense Absorbed QSA-MLA Backward（`2P-Mixed` / Coda `Q4` 両対応）

推論時は [`qsa27b_engine.cu:608-728`](../engine/src/qsa27b/qsa27b_engine.cu#L608-L728) において、**(a) Dense TC 経路**（`p0 + W_eff <= kMaxAllBlocksL(2052)` かつ全ブロック選択時）と **(b) Sparse WMMA Flash 経路**（`2052` 超または疎選択時）が分岐する。設計では**両経路に厳密対応**する（P1-8/P1-9/P1-10/P1-7 反映）。

1. **共通出力 Epilogue 随伴（`attn_o` → `k_mla_v_gate_unpack_bwd` → `w_vb_f16`）**:
   - `d_y` → `gemm_wT(A.gqa.wo)` + `Proj::AttnO` LoRA 勾配 → `d_att [W_eff, 24, 256]`。
   - [`k_mla_v_gate_unpack`](../engine/src/qsa27b/qsa27b_engine.cu#L744) の `gate` は **`qg [W_eff, H, 2·HD]` のヘッドごと後半 256 要素（`src[HD + i]`、インターリーブ）**（`k_mla_q_prep` L1689-1699）である。`k_mla_v_gate_unpack_bwd` で `d(mla_ctx) = d_att * σ(gate)` と `d_gate = d_att * mla_ctx * σ(gate) * (1 - σ(gate))` へ分離し、`d(mla_ctx)` を凍結 `A.w_vb_f16` 経由（`gemm_wT` 行スケール付 batched GEMM）で **`d(out_lat) [4, 6*W_eff, R]`** へ射影する。
2. **経路 (a) Dense TC Backward (`k_mla_bwd_dense`, `L_cur = p0 + W_eff <= 2052`)**:
   - リコンピュート時に既存 [`mla_tc_c_f16` / `mla_tc_kr_f16` / `attn_p_f16`](../engine/src/qsa27b/qsa27b_engine.cu#L291-L315) が再構築した因果 softmax 重み $P \in \mathbb{F}_{16}^{H \times W_{\text{eff}} \times L_{\text{cur}}}$ と展開済み KV 行 `[L_cur, R]`・`[HKV, L_cur, 64]` をそのまま使い：
     - $D_t^h = \langle d\,\text{out\_lat}^h_t, \text{out\_lat}^h_t \rangle$、$dP = d\,\text{out\_lat} \cdot C^\top$、$dS^h_{t,j} = P^h_{t,j}(dP^h_{t,j} - D^h_t)$（$j \le p_0+t$ マスク）
     - $dq_{\text{lat}}, dq_{\text{rope}}$ は $dS$ と KV 間の row-scaled batched GEMM；$dc_j, dk_{\text{rope},j}, d(\text{inv\_rms}_j)$ は窓内キー $j \in [\text{win\_start}, \text{win\_start}+W_{\text{eff}})$ のみ $P^\top d\,\text{out\_lat}$ ＋ $dS^\top (\cdot)$ の row-scaled batched GEMM（**atomic ゼロ・完全決定論的**、$j < \text{win\_start}$ は計算スキップ）。
3. **経路 (b) Sparse WMMA Backward（`L_cur > 2052`, `k_mla_bwd_dq_sparse` + `k_mla_bwd_p_win`）**:
   - **SMEM・非決定性対策（P1-10 解消）**: Forward で保存した `(top_blocks[W_eff, 512], n_sel[W_eff])` に対し：
     1. **`lse [W_eff, H]` 取得**: リコンピュート時は `_lse` 出力付きの学習専用フラッシュ変種 `launch_qsa_mla_sparse_flash_wmma(_2p)_with_lse`（[`d_mla_sparse_flash_wmma`](../engine/src/qsa27b/qsa27b_kernels.cuh#L2764) のエピローグで `sh_m + logf(sh_l)` を 1 ストアするのみ、通常推論カーネル無変更）を呼ぶ（既存コメント上の `k_qsa_mla_splitk_merge_lse` は decode 専用であり使用しない）。
     2. **`k_mla_bwd_dq_sparse`**: 元の KV タイル **32 行を 16 行へ半減** し（`R=512` 時も SMEM `< 65 KB` で 96 KB 枠内に余裕収容）、`d_out_lat` とのドット積から **$dq_{\text{lat}}, dq_{\text{rope}}$（全 `top_blocks` の `0..n_sel` 由来、Prompt 領域含む）** を算出。同時に窓内キー $j \in [\text{win\_start}, \text{win\_start}+W_{\text{eff}})$ にヒットした要素だけ共有 1 層バッファ **`p_win [24, W_eff, W_eff]` と `ds_win [24, W_eff, W_eff]`**（各 `25.17 MB`, FP32）へ書き出す。
     3. 窓内 KV 勾配は `p_win, ds_win` に対し **row-scaled batched GEMM（atomic ゼロ・完全決定論的）** で一括算出する。
4. **KV 3 経路随伴・ヘッド総和・STE・`q_norm` 逆伝播（P1-7, P1-9 対応）**:
   - 各キー位置 $j \in [\text{win\_start}, \text{win\_start}+W_{\text{eff}})$、KV ヘッド $g \in \{0..3\}$（`h ∈ [6g, 6g+6)` の **6 クエリヘッド和**。`c_j` 自体は `4 KV heads` 全共有のため **`dc_j` は全 24 ヘッドを合算**）：
     $$dc_j = \sum_{h=0}^{23} \sum_{t} \Big[ p^h_{t,j}\, d\,\text{out\_lat}^h_t + ds^h_{t,j}\,\text{ir}_{g(h), j}\,\text{scale}\; q^h_{\text{lat}, t} \Big]$$
     $$d\,\text{ir}_{g,j} = \sum_{h=6g}^{6g+5}\sum_t ds^h_{t,j}\Big(\langle q^h_{\text{lat},t}, c_j\rangle + \langle q^h_{\text{rope},t}, kr_{g,j}\rangle\Big)\,\text{scale},\qquad dkr_{g,j} = \sum_{h=6g}^{6g+5}\sum_t ds^h_{t,j}\,\text{ir}_{g,j}\,\text{scale}\;q^h_{\text{rope},t}$$
   - `inv_rms` は $\text{γ}_{[:64]}$ 乗算・RoPE 回転 **前** の生表現 $(u_{g,j} \in \mathbb{R}^{192}, kr^{\text{raw}}_{g,j} \in \mathbb{R}^{64})$ から計算される（[`k_mla_kv_write:1805, 1817`](../engine/src/qsa27b/qsa27b_kernels.cuh#L1805-L1817)、nope 側の $\gamma$ は `w_kb_f16` に折込済みの為 $u$ には二重適用しない）：
     $$d u_{g,j} = -\frac{\text{ir}_{g,j}^3}{256}\,d\,\text{ir}_{g,j}\;u_{g,j},\qquad d kr^{\text{raw}}_{g,j} = \gamma_{[:64]} \odot R^\top(\theta_j)\,dkr_{g,j} - \frac{\text{ir}_{g,j}^3}{256}\,d\,\text{ir}_{g,j}\;kr^{\text{raw}}_{g,j}$$
   - **2 か所の STE と 3 経路合算**:
     ① `c_raw → Q8_0/Q4_0`（Core pass≥1: **`2P Q8_0 c / FP16 kr`** 添字 `j - split`、Coda L43/L47/L51..63: **`1P Q4_0 c / Q8_0 kr`** 添字 `j`。`TwoPhaseKvDesc` と `<bool TwoPhase>` でテンプレート統一し、トークン単位 `j >= win_start` のみ書戻し）。
     ② [`latent_project:389-399`](../engine/src/qsa27b/qsa27b_engine.cu#L389-L399) の `mla_c_f16 = FP16(c_raw)` に STE を通し、$u = A.w_{\text{uk\_raw\_f16}}\cdot\text{FP16}(c_{\text{raw}})$ 経路を逆転置して合算：
     $$d(c_{\text{raw}, j}) = dc_j + \sum_{g=0}^{3} \big(A.w_{\text{uk\_raw\_f16}}^{(g)}\big)^\top du_{g,j}$$
   - 最後に `d(kr_raw)` → 凍結 `w_kr` ＋ **`B-kr` (`Proj::AttnKRope`) 勾配累積**、`d(c_raw)` → 凍結 `w_dkv`（Stage 2 は +LoRA）、$dq_{\text{lat}}$ → `w_kb_f16` 転置 → $dq_{\text{nope}}$ と $dq_{\text{rope}}$ (RoPE 逆回転) を **`256` 次元全体 RMSNorm 逆伝播**（`k_mla_q_prep_bwd`）に通し、`d_gate` とインターリーブ再結合して `d_qg` → `A.gqa.wq` + `Proj::AttnQ` へ戻し、`k_rms_bwd(eps=m->eps)` で `dx_in` を出力する。

### 5.5 Loop Pass BPTT・Volta 数値安定化・Spill 基準

- **Pass 間 BPTT**: `ω = 0` 固定（`k_loopcd_hidden` の逆伝播不要、`LoopCD` 効果は `ω = 0.15` 推論検証を Gate T2 で実施）。Coda 逆伝播後の `dm_cur` から `pass = T-1` down to `1` で `dm_cur += d(L_L39[pass])` → 16 個の層＋mixer 逆伝播 → `workspace_entry` 逆伝播 → `dm_cur` を前パスへ渡し、`pass = 1` 完了後 Pass 0 へ渡さず停止。
- **CUDA スピル登録**: 「原則 0」の曖昧表現を廃し、新規カーネル実装時は `tools/check_cuda_spills.py`（`tools/cuda_spill_baseline.json`）へ `sm_70` の新カーネルごとの実測 `STACK / LOCAL` 値を登録し、同時に既設の推論バイナリ（`libstrata_qsa27b.a`, `libstrata_qwen35_adapters.a`）のスピル行が不変であることを検証する。

---

## 6. データセット衛生・カリキュラム・所要時間見積

### 6.1 データセット・リーク対策・オフライン固定前処理

- **データ構造とリーク検査実績**:
  - `mla_v3/{train,dev}`（各 2,000 / 100 件）はすでにトークン化済み (`ids` + `asst_spans`) で `disjoint_verified: true`。
  - 一方 `/mnt/data2/qsa27b/data/recall-train-8k/16k.jsonl.gz` および `recall-eval-8k/16k.jsonl.gz` は **生テキスト**（`doc/question/fmt/...`）であり、`disjoint_verified` がない。CPU 上で 12-gram 重複率を計測したところ、`recall-train` と `recall-eval` の間に **`2.1%`（16K 文書中央値 `1.3%`, 最大 `6.1%`）・`2.2%`（8K 中央値 `2.2%`, 最大 `8.2%`）の微小重複** が実在した。
- **固定前処理手順（PyTorch 完全ゼロ）**:
  1. 既存の C++/ネイティブまたは PyTorch 非依存トークナイザで Step 0b と **100% 同一のチャットテンプレート＋トークナイザ規則** により `recall-train-{8k,16k}` を事前変換し、`ids + asst_spans` 付き JSONL に固定保存（SHA-256 マニフェスト生成）。
  2. `recall-eval-{8k,16k}` と 12-gram 重複率 **5% 超の訓練文書を完全除外** し、除外件数とクリーン済み SHA-256 をマニフェストへ記録する。
  3. **3 分割厳守**:
     - **訓練専用**: `mla_v3/train` (2,000 件) ＋ 浄化済み `recall-train-{8k,16k}`
     - **チューニング・ハイパラ選定用 (`val_tune`)**: `mla_v3/dev` (100 件) のうち **Step 0b 未採用の 76 文書**（選定バイアス遮断）
     - **最終ワンショット評価専用 (`val_final`)**: **Step 0b 同一の 24 文書**（Gate T2 で 1 回のみ使用）
     - **絶対封印**: `mla_v3/test.jsonl.gz` は設計・学習・評価の全工程を通じ完全未開封。

### 6.2 可変長窓設計・2 フェーズスケジュール・正直な計算時間見積

- **実データ分布に基づく可変長窓とマスク**:
  - `mla_v3/train` 実測ではアシスタント長 513 tok 未満が `code_agent` で `207/400`、`thinking` で `83/400` 存在し、`ja_sft` は `</think>` 相対位置が全件 `-2`（プロンプト内）である。また `n_toks = win_start + W_eff + 1 <= N` が必須。
  - よって **`W_eff = floor_mult16(min(512, N - 1 - win_start))`**（`32 <= W_eff <= 512`, `kGdnChunk=16` 倍数切り下げ）の可変長を正規サポートし、`asst_spans` 外トークンを落とす `mask[t]` と `1 / Σ_accum mask` 正規化を全損失に適用する。
  - `</think>` 優先サンプリングは **`thinking`（中央値 `574` tok）・`code_agent`（中央値 `218` tok）のみ** で発動し、`ja_sft` は通常分布どおり `asst_start` から取得する。
- **カリキュラム & ハイパラ**:
  - **Phase 1（400 steps, `ctx <= 8192`）**: `thinking` 30% / `code_agent` 25% / `recall` 20% / `ja_sft` 15% / `en_web` 10%。連続 `k=1..3` 窓 × 勾配累積 = 約 `4,096` 有効トークン/step。
  - **Phase 2（200 steps, `ctx = 16384`）**: 浄化 `recall-train-16k` 40% (`k=2` 窓) ＋ `thinking` 30% ＋ `code_agent` 20% ＋ 他 10%。
  - **T ブロック切替**: **`35 steps (T=3) → 15 steps (T=2)`** を 12 サイクル（総 600 steps）。各サイクル境界で教師再起動・生徒側の `T` 別メトリクス＋共有勾配コサイン類似度を記録。
  - **AdamW**: `lr = 3e-5`, `beta=(0.9, 0.95)`, `wd = 0.0`, `anchor_lambda = 1e-3`, `grad_clip = 1.0`, `λ_stop = 0.05`, `λ_L39 = 1.0`, 30-step warmup + cosine decay (`min_lr = 3e-6`)。自動チェックポイント＋再開（`θ, m, v, step, RNG, T-block cursor` 全保存）を標準搭載。
- **壁時計時間見積（2×V100 実測スループット基盤）**:
  - 既知実測: `10–16K` prefill ≈ `940 tok/s`（`15K ≈ 16 s`）、採点 Forward+Head ≈ `270 tok/s`（`T=3`）、Backward はリコンピュート＋`dequant_to_f16` 転置＋`lm_head` タイルを含め Forward の約 **`1.5〜2.0×`**。
  - 1 文書あたり `k=1` 窓だけ取ると毎窓 15K prefill が走り **Phase 1 ≈ 60 s/step, Phase 2 ≈ 90–100 s/step（合計 10–15 時間）** になるため、**1 文書から連続 $k = 2〜4$ 窓を取り長い Prefix を共有** させる。
  - **`k = 2〜4` 窓共有時の内訳（`4,096` 有効 tok/step 換算）**: Prefix prefill 均等割 `~8–14 s` ＋ Forward/Head `~15 s` ＋ Backward `~22–28 s` ＋ Teacher 再起動等オーバーヘッド `~2 s` ＝ **`約 45–60 s/step` → 600 steps 全体 約 `7.5〜10 時間`**（1 晩バッチで完結。学習中は毎 step で prefill / fwd+head / bwd / teacher wait の 4 内訳を実測出力）。

---

## 7. リポジトリ構成・TU 所有権・`MODEL_ADDITION_RULES.md` 準拠（P0-6 / P2-8 解消）

現在の [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu#L42-L150) は `Engine` / `Model` / `AttnLayer` を内部に閉じ込め、`qwen35_common_kernels.cuh` も単一 TU 専用、`LoopedPlan` の中間変数も private のため、まず **純粋リファクタ（「コミット 0」）** を先行させてコンパイルと境界・Rule 3/4 を成立させた上で学習コードを追加する。

1. **コミット 0（機能変更 0・純粋分離＋Rule 4 全項目パス確認）**:
   - `engine/src/qsa27b/qsa27b_engine.cu` から型定義と launcher 宣言だけを **`engine/src/qsa27b/qsa27b_engine.cuh`** と **`engine/src/qsa27b/qsa27b_ops.hpp`** へ純粋移動する（すべての `__global__` 実体は元の `qsa27b_kernels.cuh` ← **`qsa27b_engine.cu` 単独 include** に残し、Rule 3「カーネル重複コンパイル禁止」を完全遵守）。
   - **重要**: `check_model_boundaries.py` の `FLAG_LINES["qsa27b"] = 13` は `.cuh` を含めて計上されるため、移動先 `.cuh` と新規 `qsa27b_train*` を含めた合計 `is_mla/is_dense/is_qsa` 行数は **13 行以下** を維持する。
   - [`PassPlan`](../engine/src/qwen35_common/qwen35_trunk.hpp#L61-L75)（と `TrainPlan : PassPlan`）に軽量フック `on_layer_in(step_k, lid, pass, x_ptr, y_ptr)` および `on_attn_selected(step_k, d_top_blocks, d_n_sel)` を追加（未使用時は `nullptr` 分岐のみで CUDA Graph ノード数が完全不変であることを検証）。
   - **Rule 4 検証（コミット 0 単独）**: ビルド後、`qwen27b_dense` + `qsa27b (GQA & MLA)` 全バリアントで greedy / cosine similarity / CUDA スピル（既存と完全一致）/ 推論速度（CUDA Graph ノード数含む）を通過させてから次の学習実装へ進む。
2. **学習器コミット（`strata-loop-train` 専用 TU 群）**:
   - `engine/src/qwen35_common/qwen35_bwd.cu` が `engine/src/qwen35_common/qwen35_bwd_kernels.cuh` の **唯一の include 元** となり、ヘッダで `ops::bwd::*`（`gemm_wT`, `k_rms_bwd(eps)`, `k_swiglu_bwd`, `k_gdn_wy_*`, `k_conv_bwd`, `k_hybrid_kl_bwd`, `k_adamw_masked`, `k_grad_norm` 等、**モデル識別子ゼロ**）を公開し、独立静的ライブラリ **`strata_qwen35_bwd`** にビルドする（推論 `strata_qwen35_common` には混ぜない）。
   - `engine/src/adapters/looped_train.cuh` / `.cu` で `LoopTrainState`（`TrainPlan`、`eff_train[T]`、GGUF scatter 逆置換、`safetensors` + `.json` 書出）を実装し **`strata_loop_train_adapters`** とする。
   - `engine/src/qsa27b/qsa27b_train.cu` が `engine/src/qsa27b/qsa27b_train_kernels.cuh` の **唯一の include 元** となり、`k_mla_bwd_*` と 2-GPU 学習ドライバを実装して独立実行ファイル **`strata-loop-train`** を生成する（`strata-qsa27b` / `strata-qwen27b` / `strata` へ非リンク）。
   - **Rule 1 遵守＆境界検査回避防止**: `strata-loop-train` 先頭で任意の `cudaMalloc` 前に `strata::classify_model()` を呼び、`ModelVariant::Qwen35QsaMla` でなければ即 `exit(2)` する（Rule 1）。また [`check_model_boundaries.py`](../tools/check_model_boundaries.py#L73-L74) の `NON_FAMILY_EXECUTABLES` へ追加する場合も境界チェックを緩めないよう、**CPU のみで回る境界・往復検証ユニットテスト（`qwen35_bwd` 識別子検査＋`T0-a`＋`load∘save` テスト）を CI スイートへ登録**する。

---

## 8. 段階的検証ゲート（T0-a〜e および T1〜T4）

| Gate | 対象 | 合否基準・実行条件 |
| --- | --- | --- |
| **T0-a** | 全 op 数式（CPU `double` 参照） | 参照 Forward vs 解析 Backward 中心有限差分相対誤差 **`< 1e-6`**、かつ随伴内積 $\|⟨Jv,u⟩-⟨v,J^\top u⟩\|/(\|Jv\|\|u\|) < 10^{-6}$。（`mixer`, `workspace_entry`, `k_gdn_wy_*`, `MLA dense/sparse`, `u/inv_rms`, `Hybrid-KL+Stop-Guard` 全部） |
| **T0-b** | CUDA 逆伝播カーネル vs `double` 参照 ＋ 往復・マスク保護 | **`W ∈ {16, 32, 512}`**（すべて `> gemm_t=8`、16 倍数）および複数 `W_eff` で計測：FP32 経路 **`< 1e-4`**、row-scaled HMMA 経路 **`< 2e-3`**。`load∘save=id` / `save∘load=id`（ランダム行列含む全 682 テンソル一致）。1 step 更新後 `train_mask == 0` 要素が **ビット不変**。 |
| **T0-c** | 実量子化 Forward 方向微分（`±ε v`） | 各学習グループ（`entry`/`mixer`/`GDN`/`MLA`/`coda`）ごとに方向 $v$ を取り $\varepsilon$ 掃引、量子化プラトー領域での相対誤差 **`1%〜3%` 以内**（STE 整合証明）。 |
| **T0-d** | Forward 一致・リコンピュート非破壊保証 | `strata-loop-train` 前方 `logp`/`pass_h`/`S_end` が `--chunk 512` `forward_tokens` / `k_gdn_wy_recur` と **ビット一致**。リコンピュート 1 回実行後に全 KV / `idx` / `S` / `conv` のバッファハッシュが **不変**。 |
| **T0-e** | **学習前ベースライン再計測（メンテナンス窓初回）** | `C13` / `C14` を **`--chunk 512`**（`ctx=16384`, 24 文書）で計測し §1.1 表へ確定値反映（現時点では既設 `8081/8082` サーバ保護のため未実施、実行直前に必須）。 |
| **T1** | 1 文書過学習 ＋ **グループ別寄与検証** | `thinking` 文書 1 本で 30 step 回し、`entry` / `mixer` / `core GDN` / `core MLA` / `coda` **単独 ON それぞれ** で FKL・`L39`・`Δlogp` が負方向へ単調低下することを確認（符号誤り・0 勾配の完全排除）。 |
| **T2** | 本学習（Phase 1+2, 600 steps）＆評価 | `val_tune` 76 文書で選定後、Step 0b 24 文書で `C13` (`T=3`)・`C14` (`T=2`)・`ω=0.15`・**`T=1` デコード経路**（greedy 一致率＋`Δlogp(</think>)`）を一括測定。§1.2 目標照合。 |
| **T3** | 実運用・DFly2・1M VRAM 検証 | 学習後 ckpt を無改造 `strata-qsa27b` で実行：`1M` VRAM（`T=3/T=2` 空き `≥ 5.0 GiB`）、DFly2（同一長文対で **`≥ 200 rounds`, `Δmean_tau ≥ -0.05`**）、Step 0a 12 問確認。 |
| **T4** | Stage 2 / B5 移行判断 | §1.2 未達時は結果ログに基づき Stage 2（`w_dkv` LoRA）または Phase B5 を起動。 |

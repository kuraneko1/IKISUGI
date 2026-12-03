# `strata-loop-train`: PyTorch 非使用 ネイティブ CUDA `EC-MLA` + `Stop-Guard` 適応学習設計書

> **関連設計・実測ログ**: [LOOPED_MLA_QSA_DESIGN_REVIEW.md](LOOPED_MLA_QSA_DESIGN_REVIEW.md) 第 9〜11 章
>
> **前提コミット**: `feat/qsa27b-looped-v31` (`be0111c`, `a2e3f9a`)
>
> **絶対原則**: PyTorch は評価・学習の全工程で一切使用しない。学習時の前方計算は推論バイナリ `strata-qsa27b` と同一の CUDA カーネル（`Q4_0` / `Q8_0` / `FP16`・Exact KNorm・QSA Top-512 疎選択・Weight Absorption・`Option 2P-Mixed`・`B-kr`）を使用し、フレームワーク間パリティギャップ $G_0 = 0$ を構造的に保証する。

---

## 1. 背景と完了ゲート（Exit Criteria）

### 1.1 Step 0b（Section 10 / 11）で確定した現状数値

`Option 2P-Mixed`（[`be0111c`](../engine/src/qsa27b/qsa27b_engine.cu)）＋ `B-kr` 厳密 LoRA 移植により、推論側は以下を達成・検証済みである。

- **1M コンテキスト VRAM 余剰（V100-PCIE-32GB）**: `--max-context 1048576 --chunk 512 --mla-2p-gen 65536 --mla-2p-mixed --loop-b-kr` において、`T=3` で KV `8.35 GiB` / 推論後空き `5,405 MiB`（`5.28 GiB`）、`T=2` で KV `8.11 GiB` / 空き `5,733 MiB`（`5.60 GiB`）。
- **G3 パリティ**: `Q4_0/Q8_0` (`G3-A`)・`Q8_0/FP16` (`G3-B`) の 4 文書（全 `eval_start % 4`）で `FKL = 0.000e+00`, `Top-1 = 100.00%`, `L39 max rel_l2 = 0.000e+00`, CUDA Graph ON 64 トークン生成完全一致、`G3-C` 3 ターン `--serve` resume 完全一致。
- **DFly2 スモーク**: `28.30 tok/s`, `mean_tau = 2.000` (`acc = 13/22`), post-dfly2 空き `11.73 GiB`。
- **Step 0b（24 文書 / 28,379 評価トークン, 教師 = 非圧縮 `QSA-GQA Skip ω=0`）**:
  - `C9` (`T=3 1P Q4/Q8`): `ALL FKL = 0.0349`, `8–16K = 0.0596` (`Top-1 84.38%`), Reasoning `Δlogp(</think>) = +0.8544` (`|Δ|=0.9802`), `L39 rel_l2 = 0.1596 / 0.1497 / 0.1590`。
  - `C10` (`T=3 1P Q8/FP16`): `ALL FKL = 0.0315`, `8–16K = 0.0513` (`87.08%`), `Δlogp = +0.8494` (`|Δ|=0.9657`), `L39 = 0.1541 / 0.1443 / 0.1535`。
  - `C13` (`T=3 2P-Mixed + B-kr`): `ALL FKL = 0.0340` (`Top-1 92.52%`), `8–16K = 0.0573` (`84.67%`), `Δlogp = +0.8523` (`|Δ|=0.9767`), `L39 = 0.1596 / 0.1481 / 0.1574`。
  - `C14` (`T=2 2P-Mixed + B-kr`): `ALL FKL = 0.0341` (`Top-1 92.47%`), `8–16K = 0.0570` (`84.79%`), `Δlogp = +0.8384` (`|Δ|=0.9665`), `L39 = 0.1596 / 0.1597`。

**残存課題の本質**: KV 高精度化と `B-kr` で `C9 → C10` 差分の `24.5%`（`8–16K` `27.7%`）は回復したが、① `ALL FKL = 0.0340 > 0.030`、② `8–16K FKL = 0.0573`、③ `</think>`（ID=`248069`）確率の **`e^+0.85 ≈ 2.35×` 正バイアス**、④ `L39` 誤差が Pass 1 (`0.148`) → Pass 2 (`0.157`) で再発散する点（`ckpt_200` が非 MLA 教師基準のまま固定されているため）は適応学習なしでは解消しない。

### 1.2 完了ゲート（Stage 1 目標）

24 文書 `dev` スイート（教師 = 非圧縮 `QSA-GQA Skip ω=0`, 生徒 = `MLA-B4 + 2P-Mixed + B-kr`）上で以下を設定する。

| 指標 | 現状 (`C13` / `C14`) | Stage 1 完了基準 | Stage 2 / B5 移行基準 |
| --- | --- | --- | --- |
| `ALL FKL` | `0.0340` / `0.0341` | **`< 0.025`**（必須 `< 0.030`） | `≥ 0.030` 残存時 |
| `8–16K FKL` / `Top-1` | `0.0573` (`84.67%`) / `0.0570` (`84.79%`) | **`< 0.035`** / **`≥ 89%`** | `< 0.030` 未達なら §3.4 評価 |
| Reasoning `Δlogp(</think>)` / `\|Δ\|` | `+0.8523` / `0.9767` | **`\|Δlogp\| ≤ 0.15`**（`|Δ| ≤ 0.35`） | — |
| `L39 rel_l2` (`P0 → P1 → P2`) | `0.1596 → 0.1481 → 0.1574` | **単調収縮 `P2 < P1 < P0` かつ `P2 ≤ 0.12`** | — |
| 1M VRAM / DFly2 | `5.28 GiB` 空き / `τ=2.000` | **1M 空き `≥ 5.0 GiB`・DFly2 非劣化・速度差 0** | — |

---

## 2. システム全体構成（2×V100 32GB ライブストリーミング）

`L0..L23` 中間状態の事前ディスク書き出しを行わず、2 枚の V100-32GB 間で教師出力をストリーミングしながらオンライン勾配更新を行う。これにより、4K〜16K 長文・カリキュラム比率変更・`T=2`/`T=3` 動的切替をディスク容量制限なしに実行できる。

```text
+-------------------------------------------------------------------------+
| GPU 0 (V100-PCIE-32GB): Frozen Teacher Process                          |
|   既設 `strata-qsa27b --serve`（無改造）                                 |
|   Model: Qwen3.8-27B-QSA (GQA FP16 KV) + ckpt_200 + --loop-skip-prefill |
|   Command: TEACH <win_start> 248069 /dev/shm/lt_lp.fifo /dev/shm/lt_ph  |
|   出力順序 (`qwen35_trunk.cu:1307-1357` 厳密準拠):                       |
|     (1) `lt_lp.fifo` へ `B=6` 単位で FP32 logp `[W, 248320]` (約485 MiB) |
|     (2) `lt_lp.fifo` EOF 後に `lt_ph.fifo` へヘッダ+`FP16 pass_h [T,W,N]`|
+-------------------------------------------------------------------------+
                        │ (POSIX FIFO over tmpfs /dev/shm)
                        ▼
+-------------------------------------------------------------------------+
| GPU 1 (PG500-216 / V100-32GB): Student Trainer (`strata-loop-train`)    |
|   Model: QSA-MLA-B4 (Q4_K_M-Q8W 凍結) + Option 2P-Mixed + B-kr          |
|   Host 受信スレッド: 独立 pthread が `lt_lp` (485 MiB) → `lt_ph` (15 MiB) |
|   を順に一括受領し `TEACH` を即完了（デッドロック完全回避）。            |
|   Forward :                                                             |
|     - Prefill [0..win_start): 勾配無効、`single_pass_prefill` + 2P 分割  |
|     - Window [win_start..win_start+W): `W=512`、層境界のみ CKPT 保存     |
|       (Prelude L0..23 & Pass 0 Core は凍結のため CKPT 不要)              |
|   Backward:                                                             |
|     - 16K 行タイル `lm_head` Bwd → Coda (L63..L40) → Core Pass T-1..1   |
|     - 単層リコンピュート + `Gemm::dequant_to_f16()` 既存 178 MB スクラッチ|
|   Update  : 全累積ステップ終了後 FP32 Master AdamW → safetensors 保存    |
+-------------------------------------------------------------------------+
```

### 2.1 GPU 0 / GPU 1 プロセス間 FIFO プロトコルとデッドロック回避

[`TrunkEngine::eval_teach`](../engine/src/qwen35_common/qwen35_trunk.cu#L1301-L1366) の実装では、
1. まず `logp_path` を `open_eval_write` で開き、`run_eval_loop` 中に `B=6` 行単位で `eval_host_lp`（FP32 `[B, 248320]`）を逐次書き込み、`lp_fd.close_now()` する。
2. **その後で** `pass_h_path` を `open_eval_write` で開き、`kPassHMagic` ヘッダ `[4 × int32]` と `host_pass_h[0..T-1]`（各 `[W, N]` FP16）を書き込む。

したがって、トレーナーが `logp` を読み切る前に学生 Forward が GPU 0 と同期しようとすると FIFO 書き込みが詰まる可能性があるため、`strata-loop-train` はステップ先頭で以下の順序を厳守する。

- 前ステップ終了〜現ステップ開始時に非同期リーダスレッドを起動し、ホスト側の再利用バッファ `h_teacher_lp [W, V]`（`W=512` 時 `512 × 248,320 × 4 = 508.56 MB`）へ `lt_lp.fifo` を EOF まで読み切り、続けて `h_teacher_ph [T, W, N]`（`3 × 512 × 5,120 × 2 = 15.73 MB`）を `lt_ph.fifo` から読み取る。
- 一方、学生側 GPU 1 の Prefix 処理 `[0..win_start)`（特に `15K` 文書時は約 4 秒）とリーダスレッドの `TEACH` 実行を **完全並列** に走らせ、`[win_start..win_start+W)` の損失計算開始前に `th_teacher.join()` する。これにより、16K 長文でも教師実行時間をほぼ完全に隠蔽でき、かつ FIFO デッドロックもホスト OOM も発生しない。
- **注意**: `eval_teach` は `toks[0..n_toks-1]` のうち `n_scored = n_toks - 1 - eval_start` 行（位置 `pos = eval_start .. n_toks - 2` の logits、予測対象は `toks[pos+1]`）を出力する。訓練窓も厳密に `eval_start = win_start`, `n_toks = win_start + W + 1` を教師へ送り、`T_win = W = 512` 行の 1 対 1 対応を保証する。
- **Prefill chunk 上限に関する補足**: [`qwen35_trunk.cu`](../engine/src/qwen35_common/qwen35_trunk.cu#L714-L723) は `--chunk` 単位（学習時は `--chunk 512`）で進める。`[0..win_start)` は教師と同じ `single_pass_prefill = true` で処理したあと、窓 `[win_start..win_start+W)` 自体は 1 チャンク（`T = W = 512`）として `forward_tokens(toks + win_start, W, false, false, false)` で評価する必要がある（教師 `run_eval_loop` も `nt = min(max_chunk, n_scored)` で実行するため、`win_start` と `W=512` を合わせれば教師・生徒のチャンク境界が完全一致する）。

### 2.2 GPU 1 VRAM バジェット（`PG500-216` / V100 `32,768 MiB`, `ctx=16384`, `W=512`, `T=3`）

| 領域 | 内訳・算出根拠 | 容量 |
| --- | --- | ---: |
| 凍結バックボーン（64 層 + lm_head + norms） | `Q4_K_M-Q8W`（`strata-qsa27b` 起動実測より逆算） | `~17,900 MiB` |
| `Gemm` FP16 展開スクラッチ（既存） | [`TrunkEngine::init`](../engine/src/qwen35_common/qwen35_trunk.cu#L96-L98): `17408 × 5120 × 2 B`（再利用、`+0` 増） | `170 MiB` |
| `2P-Mixed` KV + Indexer | Base `ctx=16384` `Q4/Q8` + Gen `2p_gen=2048` `Q8/FP16` | `~420 MiB` |
| 学習パラメータ + FP32 状態（Stage 1 `62.85M`） | Master F32 (`251 MB`) + Run F16 (`126 MB`) + Grad F32 (`251 MB`) + AdamW `m,v` F32 (`503 MB`) | `~1,079 MiB` |
| 層境界チェックポイント（Coda `24` 層 + Core `2×16=32` 層） | 各層入口 `x_in [512, 5120]` FP16 (`5.0 MiB` × `56` + 境界 `anchor/m_prev` = `60` 面) + `GDN S_0/conv_0` スロット保存 (`30 + 2×12 = 54` 層分 × `1.62 MB`) + `top_blocks[512, 512]` & `lse[512, 24]` | `~420 MiB` |
| 単層リコンピュート作業域 | `x, y, h, ff_g, ff_u, c_raw, q, ssm_y` 各 FP32 + **GDN 16-step `S` CKPT** (`(512/16) × 128×48×128×2 B = 50.3 MB`) + 単層 KV `[W]` Δ用 | `~260 MiB` |
| Logits / Loss 作業域（GPU 1 上） | Student logits FP32 (`512 × 248320 × 4 B`) + `H2D teacher_lp` 再利用バッファ (`508.6 MB`) | `~970 MiB` |
| CUDA Context / cuBLAS / 予備 | — | `~350 MiB` |
| **合計** | — | **`~21.57 GiB / 32.0 GiB`** |

**余剰 VRAM**: **`~10.4 GiB`**。注意：`logits [512, 248320]` を 128-token サブバッチ分割（`512 → 4 × 128`, `128 × 248320 × 4 = 127 MB`）にすればさらに **`~730 MiB` 削減** でき、余剰は **`~11.1 GiB`** となる。設計上は 128-token マイクロチャンクまたは `W=512` タイル `lm_head`（`R_tile=16384`）を標準採用する。

---

## 3. 学習対象パラメータと `ckpt_200.safetensors` 完全互換仕様

[ckpt_200.safetensors](file:///home/ryu/.cache/huggingface/hub/models--sliderforthewin--Looped-Qwen3.8-27B/snapshots/121768407da1c98dc883dc5b2390cfaa06d234a3/v3.1/ckpt_200.safetensors) のヘッダ検査より、全 **682 テンソル / `62,853,632` パラメータ** の構造は以下の通りである。

| グループ | キー接頭辞・代表テンソル | 要素数 | FP32 容量 | Stage 1 学習可否・役割 |
| --- | --- | ---: | ---: | --- |
| `workspace_entry` | `norm_s/a`, `entry_a [128,10240]`, `entry_b [5120,128]`, `g_state_{base,pass,rem}`, `g_mix_{base,pass,rem}` | `2,129,920` | `8.52 MB` | **学習対象**。Anchor と前パス残差の混合比最適化 |
| `core_steps.mixer` | `core_steps.{0..15}.mixer.{norm,mix_a,mix_b,gamma*,dkappa*}` | `23,511,040` | `94.04 MB` | **学習対象（主役）**。Pass 間の高次・低次 MLA 誤差フィルタ |
| `core_steps.layer` (GDN 12層) | `in_proj_qkv` (`r=16`), `out_proj` (`r=16`), `in_proj_{a,b}` (`r=16`), `mlp.{up,down}` (`r=16`) + `{pass,rem}_delta` | `17,679,360` | `70.72 MB` | **学習対象**。GDN+MLP 全体での誤差補償 |
| `core_steps.layer` (MLA 4層) | `q_proj`, `o_proj`, `mlp.{up,down}` (`r=16`) + `k_proj`（先頭 `64` 行×`HKV=4`＝`B-kr` 部のみ） | `3,594,240` | `14.38 MB` | **`v_proj` と `k_nope`（下位 `192` 行/head）は勾配 0 凍結**。他は学習 |
| `coda` (`L40..L50`, 11層) | GDN 8 層 (`qkv,out,a,b,mlp`) + MLA 3 層 (`q,o,k_rope,mlp`; `L43,47`) | `14,612,480` | `58.45 MB` | **`L40..L50` を学習**（`v_proj`/`k_nope` は凍結）。最終出力ディストリビューション & `</think>` 整合 |
| `coda.11` (`L51` MLA 層) | `coda.11.mlp.{up,down}` と `coda.11.self_attn.{q,k,v,o}` | `1,326,592` | `5.31 MB` | **`mlp` のみ学習し `coda.11.self_attn.*` は完全凍結**（DFly2 ペア層 `L51` 保護） |

*(注：`core_steps.layer` `21,273,600` ＋ `coda` `15,939,072` ＝ `37,212,672`、`v_proj`/`k_nope`/`L51 attn` 凍結部は重み 0 更新のまま既存値を保持する。[`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu#L969-L972) は `used.size() != tmap.size()` で未使用テンソルをエラーとするため、**全 682 テンソルを 1 つも欠かさずかつ余分も入れず出力**する。)*

### 3.1 `L51` DFly2 保護および入力シフト対策

- **推論制約との整合**: `L51`（`attn_idx == kPairedSlot0 = 12`）の `B-kr` を `L.attn_idx < kPairedSlot0` で無効化したため、`coda.11.self_attn.*` を凍結しても推論時の `L51` Attention/KV はベースモデルと不変に保たれる。
- **上流シフトへの保険**: ただし `L40..L50`（`coda.0..10`）を更新すると `L51` への入力隠れ状態分布が変化し、DFly2 の採択長 `mean_tau` が微動するリスクがある。対策として、① **Gate T3 で DFly2 (`dfly2-p5`) 実測 `mean_tau` 検査を必須化** し、② もし劣化が見られた場合に即有効化できるよう、設計上 `--l51-anchor-w`（`L51` 入力状態 $h_{51}$ と教師/非適応 `L51` 入力状態との相対 L2 正則化項）のフックを `qsa27b_train.cu` に組み込む。

### 3.2 `alpha_eff` / `beta_eff`・`pass_delta` / `rem_delta`・`B-kr` の厳密逆伝播式

[`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu#L717-L869) のローダ／プリフォールド数式をそのまま微分化し、推論時アンフォールド＝学習時表現の乖離をなくす。

1. **コアステップ $i$ のパススロット計算（[`looped_adapter.cu:626, 773-778`](../engine/src/adapters/looped_adapter.cu#L773-L778)）**:
   - 有効パス数 `T` に対し、`pass ∈ {1, …, T-1}`・`p_slot = pass - 1`・`max_slot = max(0, T_max - 2)`（設定 JSON 既定 `T_max=4` 時は `max_slot = 2`、`ns_slots = 7`）として：
     $$p_i = \min(p_{\text{slot}}, \min(\text{ns\_slots}-1, \text{max\_slot})), \quad r_i = \min(T - 1 - \text{pass}, \min(\text{ns\_slots}-1, \text{max\_slot}))$$
   - Forward ゲート：
     $$g_{p_{\text{slot}}}[k] = \frac{\alpha_{\text{lora}}}{r} \Big(1 + \text{pass\_delta}[p_i, k] + \text{rem\_delta}[r_i, k]\Big), \quad k \in [0, r)$$
   - Backward では各パス計算で得た $\frac{\partial \mathcal{L}}{\partial g_{p_{\text{slot}}}[k]}$ を単に次のように累積加算する：
     $$\frac{\partial \mathcal{L}}{\partial\,\text{pass\_delta}[p_i, k]} \mathrel{+}= \frac{\alpha_{\text{lora}}}{r} \frac{\partial \mathcal{L}}{\partial g_{p_{\text{slot}}}[k]}, \quad \frac{\partial \mathcal{L}}{\partial\,\text{rem\_delta}[r_i, k]} \mathrel{+}= \frac{\alpha_{\text{lora}}}{r} \frac{\partial \mathcal{L}}{\partial g_{p_{\text{slot}}}[k]}$$
   - **重要**: `T=3`/`T=2` の併用訓練時に参照されない `pass_delta[2..6]`・`rem_delta[2..6]` は勾配 `0` かつ Anchor 対象外とし、`ckpt_200` の値を保持する。

2. **`workspace_entry` の `tanh` ヤコビアンおよび `cross_pass_mixer`（[`looped_adapter.cu:722-725, 947-950`](../engine/src/adapters/looped_adapter.cu#L722-L725)）**:
   - $u_s[c] = g_{\text{state\_base}}[c] + g_{\text{state\_pass}}[p_i, c] + g_{\text{state\_rem}}[r_i, c]$、$g_s[c] = \tanh(u_s[c])$。
   - Backward では $\frac{\partial \mathcal{L}}{\partial u_s[c]} = (1 - g_s[c]^2)\,\frac{\partial \mathcal{L}}{\partial g_s[c]}$ を掛け、`base / pass[p_i] / rem[r_i]` へ同一勾配を加算する。`g_mix`, `gamma`, `delta_kappa` は線形和なのでそのまま加算。

3. **GDN `in_proj_a` / `in_proj_b` の非フォールド表現（勾配計算とフォールド一致）**:
   - 推論では `k_fold_lora_f16_to_f32` で `eff[n_out, n_in] = base_w + (B * g) @ A` へ畳み込む。学習時は `ckpt_200` 読み込み時に `base_w` (`L.alpha`, `L.beta`) に加え `(A, B, gate)` 自体を独立保持して Forward で `W_base @ h + B * g @ (A @ h)` と計算しても、あるいは毎回ステップ先頭で `eff` を再フォールドして `d_eff [HV, N]` から `dB, dA, dg` へ逆算しても数学的に等価である。
   - VRAM と演算量のバランスより、**毎回ステップ更新直後に `k_fold_lora_f16_to_f32` で `eff_train[p_slot]` を作り直し、Backward 時は一時保持する `act_h [W, N]` に対して `eff_grad → d_eff [HV, N]`（`HV × N = 48 × 5120 = 245,760` 要素＝わずか `0.98 MB`!）から `dA, dB, dg` へ連鎖律展開** する。これにより、Forward 実装（`k_gdn_ab` / `f32mm` + `k_gdn_gb`）を推論と完全に同一化できる！

4. **`B-kr` の勾配書戻し**:
   - MLA 層では Forward の `latent_project` と同じく `kr_delta = (B_kr * g) @ (A @ h)` を加算する（`B_kr [HKV*64, 16]` は `k_proj.lora_b` 各ヘッド `g=0..3` の先頭 `64` 行スライス）。
   - Backward で得た $\frac{\partial \mathcal{L}}{\partial B_{\text{kr}}}$ は、`k_proj.lora_b` の各ヘッド先頭 `64` 行にのみ加算し、下位 `192` 行（`k_nope`）の勾配は厳密に `0` に保つ。`A`（`k_proj.lora_a`）・`gate`・`{pass,rem}_delta` へはそのまま逆伝播する。

### 3.3 GGUF ヘッド順列 (`PERM_*`) の往復逆置換とラウンドトリップテスト

[`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu#L658-L693) ではロード時に HF→GGUF 順列置換を行っている（`v_per_k = HV / HK = 3`, `perm_v[i] = (i % HK) * v_per_k + (i / HK)`、`inverse_perm_v[perm_v[i]] = i` で対称）。
- **原則**: GPU 上の学習用マスタテンソル（FP32）は **最初から GGUF 順列状態** で保持して計算し、`safetensors` 書き出し直前にホスト上で `PERM_ROWS_HV`・`PERM_ROWS_GDN_QKV`・`PERM_COLS_GDN_OUT` の厳密逆置換を適用する。
- **検証義務（Gate T0 に組込）**: 学習 0 ステップで `ckpt_200.safetensors` をロード → 即セーブしたファイルが元の `ckpt_200.safetensors` と **全 682 テンソル・全要素でビット一致（または FP32 差 `0.0`）** することをテストでアサートする。

### 3.4 Stage 2 拡張（Stage 1 未達時のエスカレーションパス）

Stage 1 評価（Gate T2）で `8–16K FKL` が `< 0.030` に届かない場合に限り、第 2 段階を実施する：
1. **Stage 2 (`w_dkv` 低ランク LoRA, `~0.6M` 追加パラメータ)**: `L27,31,35,39,43,47`（`L51` 除く）の圧縮射影 `w_dkv [5120 → R]` に残差 LoRA（`r=16`, `pass_delta`/`rem_delta` 付、初期 `lora_b = 0`）を追加。推論 [`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu) 側にオプショナルテンソル読込フラグを追加する（`used.size() == tmap.size()` 制約を維持）。
2. **Phase B5**: Stage 2 でもプロンプト共有 `Q4/Q8` 基底誤差（`C9→C10` の残り `75%`）が支配的と判明した場合、Section 9.3 のマルチパス共分散によるベース `U_0` 更新へ進む。

---

## 4. 損失関数と勾配数式

トークン位置 $t \in [0, W)$、ボキャブラリ $V = 248,320$ の学生ロジット $z_t \in \mathbb{R}^V$、教師対数確率 $\ell^T_t = \log p^T_t$ に対し：

$$\mathcal{L}(t) = \underbrace{0.8\,\text{FKL}(p^T_t \| p^S_t) + 0.2\,\text{RKL}(p^S_t \| p^T_t)}_{\mathcal{L}_{\text{distill}}(t)} + \lambda_{\text{stop}}\,\mathcal{L}_{\text{stop}}(t) + \lambda_{\text{L39}}\,\mathcal{L}_{\text{L39}}(t)$$

1. **全語彙ハイブリッド KL 勾配（1 カーネル融合 `k_hybrid_kl_bwd`）**:
   - 数値安定 LogSoftmax により $p^S_t[v] = \text{softmax}(z_t)[v]$, $\ell^S_t[v] = \log p^S_t[v]$ を算出。
   - ブロックリダクションで $\text{RKL}_t = \sum_v p^S_t[v](\ell^S_t[v] - \ell^T_t[v])$ を計算（併せてログ用 `FKL` を積算）。
   - 解析勾配：
     $$\frac{\partial \mathcal{L}_{\text{distill}}(t)}{\partial z_t[v]} = \frac{1}{W} \Big[ 0.8\,(p^S_t[v] - \exp(\ell^T_t[v])) + 0.2\,p^S_t[v]\big((\ell^S_t[v] - \ell^T_t[v]) - \text{RKL}_t\big) \Big]$$
   - FKL・RKL ともロジットに対し純 1 次微分が閉形式で求まるため **Softmax 逆伝播を分離せず 1 カーネルで完了** する。

2. **Stop-Guard（思考早期打切り + 無限延長の両抑止）**:
   - `</think>`（ID=`248069`）および EOS（`248046`, `248044`）に対し、$\Delta_k = \ell^S_t[k] - \ell^T_t[k]$ を評価（`</think>` が未出現または確率極小 $\ell^T_t[248069] < -20$ の位置では勾配暴走防止のためマスク、あるいは教師側で `>-20` のトークンのみフル適用、極小位置は正側抑制 `0.1×` のみ）。
   - `</think>` 損失（$\delta = 0.1$）：
     $$g_{\text{asym}}(\Delta) = \begin{cases} \text{huber}'_\delta(\Delta) + 1.0 \cdot \Delta & (\Delta > 0) \\ \text{huber}'_\delta(\Delta) & (\Delta \le 0) \end{cases}$$
   - LogSoftmax の勾配 $\frac{\partial \ell^S_t[k]}{\partial z_t[v]} = \delta_{kv} - p^S_t[v]$ をそのまま `dz_t` に加算する：
     `dz_t[k] += g_stop`, `dz_t[v] -= g_stop * p^S_t[v]`（同一カーネル内で `g_sum` に合算可能！）。
   - EOS 2 トークンには `0.25 × huber'_δ(Δ_eos)` を適用し、思考抑制の副作用による EOS 先延ばし（無限ループ化）を防ぐ。

3. **Core 出口 (`L39`) パス収縮 MSE ($\mathcal{L}_{\text{L39}}$)**:
   - パス $p \in \{1, \dots, T-1\}$ ごとに教師 $m^T_{p,t} \in \mathbb{R}^N$ と学生 $m^S_{p,t} \in \mathbb{R}^N$ を比較：
     $$\mathcal{L}_{\text{L39}} = \frac{1}{W}\sum_{t=0}^{W-1} \sum_{p=1}^{T-1} w_p \frac{\|m^S_{p,t} - m^T_{p,t}\|_2^2}{\|m^T_{p,t}\|_2^2 + \epsilon}$$
     （`T=3`: $w_1 = 0.4, w_2 = 1.0$、第 2 パス最終状態を重視しつつ Pass 1 からの単調収縮を強制；`T=2`: $w_1 = 1.0$）。
   - **重要（Stop-Gradient バグ防止）**: 上記 $\frac{\partial \mathcal{L}_{\text{L39}}}{\partial m^S_{p,t}}$ は **Backprop ループ中の Pass $p$ の終了点に正しく注入** し、Pass $p$ 内部の Core 16 層と Mixer 16 個の両方へ伝播させる（Pass $T-1$ の末尾出力へも同様に注入）。

4. **Anchor 正則化**:
   - 更新ステップ末尾（AdamW 呼び出し時）に勾配へ $\lambda_{\text{reg}}(\theta - \theta_{\text{init}})$ を加算（初期 $\lambda_{\text{reg}} = 10^{-3}$、`weight_decay` と独立制御）。

---

## 5. CUDA Backward カーネル詳細設計

### 5.1 凍結量子化線形層と `lm_head` タイル逆伝播

[`TrunkEngine::apply`](../engine/src/qwen35_common/qwen35_trunk.cu#L361-L377) で使う重み `Mat { d, type, n_in, n_out }` に対し、逆伝播は $dX[W, n_{\text{in}}] = dY[W, n_{\text{out}}] \, W[n_{\text{out}}, n_{\text{in}}]$ となる（行優先表示の `cublasGemmEx` では $(C^T) = W^T \, dY^T$ すなわち `opA=CUBLAS_OP_N, opB=CUBLAS_OP_N, m=n_in, n=W, k=n_out`）。

- **Core / Coda 全投影（`qkv, zg, ssm_out, gate, up, down, w_dkv, w_q, w_uo` 等）**:
  - [`Gemm::dequant_to_f16`](../engine/include/strata/prefill/gemm.hpp#L86) を呼び出し、**既に確保済みの `gemm.scratch()` (`170 MiB`) へ直接 `W_f16 [n_out, n_in]` を展開** し、`cublasGemmEx(CUBLAS_COMPUTE_32F)` で `dX` を算出する（複数並列経路たとえば `gate` + `up` は加算フラグ `beta=1.0f` で累積）。
  - **注**: `n_out × n_in` が最大なのは MLP `up/gate/down` の `17408 × 5120 = 89.1M` 要素であり、これは `gemm_scratch_elems` の定義サイズと完全一致するため **一切あふれない**。
  - 一方 MLA 吸収用の展開重み `w_kb_f16` [HKV, R, 192]・`w_vb_f16` [HKV, 256, R]・`w_kr`（すでに FP16/F32 常駐）も `cublasGemmStridedBatchedEx` でそのまま転置積が取れる。
- **`lm_head`（`[248320, 5120]` = `1.27B` 要素）**:
  - 量子化行バイト数 `row_bytes = ggml_row_bytes(w.type, n_in)` 単位で `R_tile = 16,384` 行ずつ分割（16 回ループ、`16384 × 5120 = 83.9M < gemm_scratch_elems`）。
  - ループ `r0 = 0, R_tile, ...` ごとに `dequant_to_f16(w.type, w.d + r0 * row_bytes, scratch, rc, 5120)` → `cublasGemmEx`（初回 `beta=0`、以降 `beta=1.0f`）で `dh [W, 5120]` へ直接累積する。**新規デクアントカーネルは 0 本・追加 VRAM も 0 バイト** である。

### 5.2 層境界アクティベーション・チェックポイント戦略

Core 16 層×2 追加パス (`32` 層ステップ) ＋ Coda 24 層 (`L40..L63`) の合計 `56` 層ステップについて、順伝播では **各層の入口状態のみ** を保存する（`L0..L23` および `Pass 0` は勾配停止点より前なので保存不要、`anchor [512, 5120]` と `m_0 / m_prev` はパス入口 1 回のみ保存）。
- 各層境界 $k \in [0, 56)$ に保存するもの：
  1. `x_in[k]`: FP16 `[W, N]` (`5.24 MB` × `56` = `293 MB`)
  2. GDN 層のみ：`S_pre[k]` BF16 `[128, 48, 128]` (`1.57 MB` × `42` GDN ステップ = `66 MB`), `conv_pre[k]` FP32 `[10240, 3]` (`123 KB` × `42` = `5 MB`)
  3. MLA 層のみ：Forward で計算済みの `top_blocks[k]` `int32 [W, 512]` (`1.05 MB` × `14` = `15 MB`), `n_sel[k]` (`2 KB`), `lse[k]` FP32 `[W, 24]` (`49 KB`)。
- Backward で層 $k$ を処理する直前に、単層の作業バッファ（共有）へ `x_in[k]` のみからその 1 層を Forward リコンピュートする（KV 書き込みとポインタ切替なし、あるいは現ウィンドウ `[win_start..win_start+W)` の KV のみ読む）。

### 5.3 GDN Backward（厳密解析逆伝播＋16-step BF16 チェックポイント）

[`qwen35_trunk.cu:438-498`](../engine/src/qwen35_common/qwen35_trunk.cu#L438-L498) および [`qwen35_common_kernels.cuh:96-255`](../engine/src/qwen35_common/qwen35_common_kernels.cuh#L96-L255) の計算グラフを逆に辿る：

1. **リコンピュート時に得る中間量**: `qkv_b`, `hc_b` (conv+SiLU+QK L2-norm 後), `g` (pre-exp), `beta`, `z`, `gdn_oraw` (`[W, HV, 128]`), 16 ステップごとの状態チェックポイント `S_chk [(W/16), 128, HV, 128]` BF16 (`50.3 MB` 単層共有バッファ)。
2. **`ssm_out` + `LoRA` 逆伝播**: `d_y` → `d(gdn_y)`（Freeze `L.ssm_out` GEMM + `GdnOut` LoRA 勾配）。
3. **出力ゲート + RMSNorm 逆伝播（`k_gdn_rmsnorm_gate_bwd`）**:
   `y_col = o_norm * gamma[col] * d_silu(z_col)`、`scale = rsqrt(mean(o^2) + eps)`、`o_col = oc / sqrt(S)` から解析的に `d_oc`・`d_z` を算出（1 カーネル、全トークン独立並列）。
4. **Delta-Rule 逆時間走査（`k_gdn_bwd_recur`, `HV=48` ブロック, 共有メモリ+レジスタ維持）**:
   - 各ヘッド `h` が 16-token セグメントごとに最新の `S_chk` から `S_t` を前向き再生しつつ直近 16 ステップをレジスタ/SMEM に保持し、$t$ を降順に走査：
     - $o_t = \frac{1}{\sqrt{S}} S_t^T q_t \implies dS_t \mathrel{+}= \frac{1}{\sqrt{S}} q_t d o_t^T,\; d q_t = \frac{1}{\sqrt{S}} S_t d o_t$
     - 更新則 $\tilde{S}_t = g_t S_{t-1} + k_t \delta_t^T,\; \delta_t = \beta_t (v_t - g_t S_{t-1}^T k_t)$（$g_t = \exp(\text{gate}_t)$）より：
       - $d k_t \mathrel{+}= d \tilde{S}_t \delta_t$, $d \delta_t = d \tilde{S}_t^T k_t$
       - $d \beta_t = \langle d\delta_t,\, v_t - g_t S_{t-1}^T k_t \rangle$, $d v_t = \beta_t\, d\delta_t$
       - 状態勾配連鎖：$S_{\text{tmp}} = d \tilde{S}_t$, $k_v\text{-grad}: dS_{t-1} = g_t (S_{\text{tmp}} - \beta_t k_t d\delta_t^T)$, $d k_t \mathrel{+}= -g_t \beta_t S_{t-1} d\delta_t$
       - 減衰率勾配：$d(\text{gate}_t) = g_t \big( \langle S_{\text{tmp}}, S_{t-1} \rangle - \beta_t \langle d\delta_t, S_{t-1}^T k_t \rangle \big)$
   - ※ **窓をまたぐ `dS_{win_start-1}` の扱い**: ステップ単位の打ち切り BPTT（Truncated BPTT over active window `W=512`）とし、ウィンドウ開始点より過去のプレフィル `[0..win_start)` へは `dS` を流さない。なお BF16 状態丸めには STE（恒等ヤコビアン）を適用する。
5. **Conv1d + SiLU + L2-Norm 逆伝播（`k_conv_bwd`, 128 スレッド/チャネルブロック）**:
   - 前方順の `L2-norm (Q, K)` ヤコビアン → `SiLU'(sum)` → 因果 4-tap `conv1d` 転置 (`d_qkv[t] += w[k] * d_sum[t + 3 - k]` for valid `t + 3 - k < W`)。
6. **`alpha` / `beta` / `qkv` / `zg` 線形層と LoRA 勾配**:
   - `d(gate_t)` と `d(beta_t)` に `k_gdn_gb` の微分（`dt, ssm_a` 係数含む）を適用 → `eff` 展開重み GEMM + §3.2 記載の `d_eff → dA, dB, dg` 連鎖律 → 全入力勾配を `dh_attn_in` に合算し、`k_rms_bwd` を経て `dx_in` へ返す。

### 5.4 Sparse Absorbed QSA-MLA Backward（`2P-Mixed` 対応・窓限定 KV 勾配）

[qsa27b_engine.cu:480-560](../engine/src/qsa27b/qsa27b_engine.cu#L480-L560) に対応する Absorbed MLA 逆伝播を、保存済み `(top_blocks[W, 512], n_sel[W], lse[W, H])` 固定疎マスク上で実行する。
*（注：QSA Indexer `top_blocks` は離散 Top-K のため **選択インデックス自体はストップ勾配** とする。学習の主目的は MLA 値・出力補償であり、Indexer 重み自体も凍結されている。）*

- **Forward 保持値の活用**: 単層リコンピュート時に `q_nope`, `q_rope`, `q_lat` (`w_kb_f16 @ q_nope_f16`), `mla_ctx`, `gate` (`wq` 下半 `H*HD` 出力), `out_lat` (`P @ C`), `lse [W, H]`（学習用単層リコンピュート呼び出し時のみ `lse = m + log(l)` を記録。既存の `k_qsa_mla_splitk_merge_lse` は既に `lse_out` を持つ）を再生成する。
- **`d_att` → `k_mla_v_gate_unpack_bwd` → `d(out_lat)`**: まず [`attn_forward`](../engine/src/qsa27b/qsa27b_engine.cu#L364-L366) の `attn_o`（凍結 `A.gqa.wo` + LoRA `Proj::AttnO`）から `d_att` を得た後、[`k_mla_v_gate_unpack`](../engine/src/qsa27b/qsa27b_engine.cu#L744)（`att = mla_ctx * sigmoid(gate)`）を逆伝播して `d(mla_ctx)` と `d_gate` を分離し、`cublasGemmStridedBatchedEx` で凍結 `A.w_vb_f16` 経由の `d(out_lat)` を算出する。
- **Flash 2 カーネル疎 Attention 逆伝播**:
  1. **`k_mla_bwd_dq`**（1 CTA / query token `t`, shared memory で KV タイル 32 行読み込み — atomic ゼロ）：
     - 保存した `top_blocks[t]` を走査し、再構築したアテンション重み $p_{t, j} = \exp(s_{t, j} - \text{lse}_t)$（`s_{t, j} = \text{dot}_{t, j} \cdot \text{inv\_rms}_j \cdot \text{scale}`）から $D_t = \langle d\,\text{out\_lat}_t, \text{out\_lat}_t \rangle$ を求め、
       $$d s_{t, j} = p_{t, j}\,\big(\langle d\,\text{out\_lat}_t,\, c_j \rangle - D_t\big)$$
       から $d q_{\text{lat}, t}, d q_{\text{rope}, t}$ を出力。続いて `w_kb_f16` 転置 → `d(q_nope)`、[`k_mla_q_prep`](../engine/src/qsa27b/qsa27b_engine.cu#L385) 逆伝播で `(d_q_nope, d_q_rope, d_gate)` と RoPE 逆回転・`q_norm` ヤコビアンを合算し `d_qg` → 凍結 `A.gqa.wq` + `Proj::AttnQ` LoRA へ戻す。
  2. **`k_mla_bwd_dkv_win`**（`2P-Mixed` 計算窓 `[win_start..win_start+W)` 内のキー $j \ge \text{win\_start}$ だけ処理）：
     - **計算量削減の本質**: プロンプト区間の `[0..win_start)` キーは凍結領域（`single_pass_prefill` 済み、かつ Window 外への KV 勾配逆伝播は Truncated BPTT の対象外）なので **勾配加算を丸ごとスキップ** し、窓内キー $j \in [\text{win\_start}, \text{win\_start}+W)$ のみに限り `atomicAdd`（FP32）で `dc_j`, `d(k_rope_j)`, `d(inv_rms_j)` へ累積する。16K 文書でも Attention 逆伝播コストが `W=512` 定数時間で済む。
- **`inv_rms` / RoPE / `k_norm` / `c_kv` 逆伝播（STE on `Q8_0 c_kv`）**:
  - $\text{score} = (\langle q_{\text{lat}}, c_j \rangle + \langle q_{\text{rope}}, k_{\text{rope}, j} \rangle) \cdot \text{inv\_rms}_j \cdot \text{scale}$。
  - 窓内の各キー $j$ は `[win_start..win_start+W)` 内で計算された `k_rope`（FP16、正確な RoPE 逆回転 $R(-\theta_j)$ を適用）および量子化前表現を持つ。
  - `Q8_0` 量子化には STE（`d(c_raw) = dc_j`）を適用し、`k_norm`（`mla_u_f32 [192]` と `mla_kr_raw [64]` の全 `256` 次元結合 RMS 逆正規化：`inv_rms = rsqrt(ss/256 + eps)`）の正確な連鎖微分を経て `d(kr_raw)` と `d(u_f32)`・`d(c_raw)` を得る：
    - `d(kr_raw)` は凍結 `A.w_kr` ＋ **`B-kr` 勾配累積**（§3.2 (4)）へ流す。
    - **`d(u_f32)`（`A.w_uk_raw_f16` 経由の接続）**: [`latent_project`](../engine/src/qsa27b/qsa27b_engine.cu#L390-L400) 上で $u_{\text{f32}} = A.w_{\text{uk\_raw\_f16}} \cdot c_{\text{raw}}$ から生成されているため、`d(inv_rms_j)` による `d(u_f32)` 成分も **`A.w_uk_raw_f16` 転置** 経由で正確に `d(c_raw)` へ合算し、`A.w_dkv` 経由で `dh_attn_in` へ戻す（Stage 1 では `w_dkv` 凍結のため `dh_attn_in` のみ更新、Stage 2 有効時は `w_dkv` LoRA も更新。T0 有限差分で誤差 `< 1e-4` を直接検証する）。

### 5.5 Loop Pass 間 BPTT と Volta `sm_70` 安定化

1. **Pass 間逆伝播（[`LoopedPlan::run_layers`](../engine/src/adapters/looped_adapter.cu#L1199-L1251) の厳密逆順）**:
   - Coda (`L63`→`L40`) 逆伝播後の `dx` が、もし `--loop-cd-omega` が `0` でなければ `k_loopcd_hidden` の逆分配を行い、既定学習時 `ω = 0` ならそのまま Pass `T-1` 出口 `dm_cur` となる。
   - For `pass = T - 1` down to `1`:
     - `dm_cur += d(L39_contract_loss[pass])`（§4.3 の相対 MSE 勾配を注入！）
     - `dm_prev_accum = 0`（前パス出口への合算バッファ）
     - For `i = 15` down to `0` (`L39` → `L24`):
       - 層 `i` の逆伝播を実行 → 層入力勾配 `dx_layer_in` を得る。
       - **`cross_pass_mixer[i]` 逆伝播**: `y_eff = dk_eff * x + g_eff * (m_prev_hat + mix_b(mix_a(m_prev_hat)))` より、次層からの `dx_layer_in` を `dx`（前の `i-1` 層へ）と `dm_prev_step`（`dm_prev_accum += dm_prev_step`）、および `mix_a, mix_b, dk_eff, g_eff, norm` 勾配へ分配する（注意：`i == 0` 時は `y_add = nullptr`、それ以外は前の残差 `e.y` も通る）。
     - 最後に **`workspace_entry` 逆伝播**: `mix(anchor, m_prev)` への入力勾配 `dx` を `dm_prev_from_entry` と `workspace_entry` パラメータ勾配へ分配し、`dm_cur = dm_prev_accum + dm_prev_from_entry` を Pass `pass - 1` へ渡す。`pass == 1` の計算後、Pass 0 側への `dm_cur` は破棄して停止（Pass 0 完全凍結）。
2. **数値精度とスピル制御（`sm_70`）**:
   - すべての中間活性チェックポイントは空間節約のため FP16/BF16 とするが、**勾配累積バッファ・AdamW `m, v`・L39 MSE・KL 損失はすべて FP32** とする。
   - **CUDA スピル制約**: 新規 Backward カーネル（`qwen35_bwd_kernels.cuh`, `qsa27b_train_kernels.cuh`）は共有メモリ＋ワープシャッフルで構成し、`tools/check_cuda_spills.py --list` で確認できる全ホットカーネル（特に `k_gdn_bwd_recur`, `k_mla_bwd_dq`, `k_mla_bwd_dkv_win`, `k_hybrid_kl_bwd`）の `STACK / LOCAL` を原則 `0` に抑える（`expf`/`rsqrtf` による不可避な微小スタックが出ないよう構成）。

---

## 6. データセット・カリキュラム・学習スケジュール

### 6.1 データ衛生管理（リークゼロ）

- **訓練データ専用**:
  - `/mnt/data2/qsa27b/data/mla_v3/train.jsonl.gz`（2,000 件：`recall`, `en_web`, `ja_sft`, `thinking`, `code_agent` 各 400 件、最大 8,192 tok、非重複検証済み）
  - `/mnt/data2/qsa27b/data/recall-train-8k.jsonl.gz` および `recall-train-16k.jsonl.gz`（8K–16K 疎選択仕上げ用）
- **検証専用**: `mla_v3/dev.jsonl.gz` ＋ `recall-eval-16k.jsonl.gz`（Step 0b 同一 24 文書＋残余 dev）。
- **絶対禁止**: `/mnt/data2/qsa27b/data/mla_v3/test.jsonl.gz` は設計・実装・学習・チューニングの全期間を通じて一切参照・開封しない。

### 6.2 窓サンプリングと 2 フェーズカリキュラム

- **損失窓の選び方（1 サンプル = Prefix `[0..win_start)` + Active `[win_start..win_start+W)`、`W=512`）**:
  - `asst_spans` を持つ `ja_sft` / `thinking` / `code_agent` はアシスタント発話開始位置以降（`</think>` ID=`248069` を含む区間を優先サンプリングし、Stop-Guard の有効サンプル率を高める）から `W=512`（端数切り捨てまたはパディングマスク）を切り出す。
  - `recall` / `en_web` (`8–16K`) は後半疎選択領域（例：`win_start ≈ N - 1024` または `N - 512`、残りトークン数が `≥ 512` のランダムオフセット）を切り出し、実 QSA Top-512 疎選択を通過させる。
- **スケジュール**:
  - **Phase 1（安定化・400 steps, `ctx ≤ 8192`）**: `thinking` 30% / `code_agent` 25% / `recall` 20% / `ja_sft` 15% / `en_web` 10%。窓 `W=512` × 8 勾配累積 = `4,096 tok/step`。
  - **Phase 2（長文疎仕上げ・200 steps, `ctx = 16384`）**: `recall-train-16k` 40% ＋ `thinking` 30% ＋ `code_agent` 20% ＋ 他 10%。
  - **マルチパス両対応比率**: 各ステップごとに確率 **`T=3` 70% / `T=2` 30%** で切り替え（同一勾配累積バケット内では同 `T` を維持して正規化ずれを防ぐ）。
  - **Optimizer & Hyperparams**: AdamW（`lr = 3e-5`, `beta1 = 0.9, beta2 = 0.95`, `eps = 1e-8`, `weight_decay = 0.01`, `anchor_lambda = 1e-3`, `grad_clip = 1.0`, 線形ウォームアップ 30 steps → コサイン減衰 570 steps min lr `3e-6`）。`λ_stop = 0.5`, `λ_L39 = 1.0`。
  - **計算時間見積**: Step 0b の 24 文書（`28,379` 評価＋`101,183` prefill tok）が `213s` で完了していることから、`1 step`（`4,096` 訓練 tok）あたり Forward+Backward 約 `5〜8 秒` → 600 steps 全体で約 **`50〜80 分`**（2×V100）で完走できる。

---

## 7. リポジトリ配置・`MODEL_ADDITION_RULES.md` / 境界チェック準拠

[`tools/check_model_boundaries.py`](../tools/check_model_boundaries.py) および [`docs/MODEL_ADDITION_RULES.md`](MODEL_ADDITION_RULES.md) を厳守し、既存の推論バイナリとモデルファミリー境界を一切汚染しない構成をとる。

1. **ファイル配置**:
   - `engine/src/qwen35_common/qwen35_bwd_kernels.cuh`: 共通 Backward CUDA カーネル（`RMSNorm`, `SwiGLU`, `GDN recur/conv/ab`, `Hybrid-KL+Stop-Guard`, `AdamW`, `grad_norm`）。**モデル識別子（`is_mla`, `is_dense`, `is_qsa` 等）は一切禁止**。
   - `engine/src/adapters/looped_train.cuh` / `.cu`: `WorkspaceEntry`・`CrossPassMixer`・`LoopPatch` のパラメータ管理、勾配計算、AdamW 更新、GGUF 逆順列変換＋`safetensors` ライタ（`qwen35_common` と `adapters` のみ include）。
   - `engine/src/qsa27b/qsa27b_train_kernels.cuh` / `engine/src/qsa27b/qsa27b_train.cu`: `k_mla_bwd_dq`, `k_mla_bwd_dkv_win`, `k_mla_k write bwd` と 2-GPU ライブ FIFO 学習ドライバ本体。
     - **境界チェック厳守**: `qsa27b/` の `FLAG_LINES = {"qsa27b": 13}`（[`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) の既存 13 行で上限いっぱい）のため、`qsa27b_train*` 内には **`is_mla` / `is_dense` / `is_qsa` に一致する行を 0 行** とする（`qsa27b_train` はそもそも MLA 専用パスのみ起動し、起動時に `strata::classify_model()` で `ModelVariant::Qwen35QsaMla` のみを許可して弾く）。
     - **推論バイナリ非汚染**: [`engine/cmake/strata_gpu_engine.cmake`](../engine/cmake/strata_gpu_engine.cmake) に専用静的ライブラリ `strata_loop_train` と独立実行ファイル **`strata-loop-train`** を定義し、`strata-qsa27b` / `strata-qwen27b` / `strata` へは一切リンクしない。
     - [`tools/check_model_boundaries.py`](../tools/check_model_boundaries.py#L73-L74) の `NON_FAMILY_EXECUTABLES` に `"strata-loop-train"` を登録し、`python3 tools/check_model_boundaries.py --no-allowlist` が引き続き `ok` を返す状態を維持する。

---

## 8. 段階的検証ゲート（T0〜T4）とレビュー用論点（Open Questions）

### 8.1 検証計画（PyTorch 完全ゼロ）

1. **Gate T0（単体数値微分チェック & ラウンドトリップ — 実装最優先ゲート）**:
   - `safetensors` ロード→0-step セーブの往復テストで `ckpt_200.safetensors` と全 682 テンソル一致を検証。
   - 小規模テスト入力（`W=8`, `N=5120`, `L=1` 層ずつ）上で `k_hybrid_kl_bwd`, `Stop-Guard`, `GDN`, `MLA sparse`, `B-kr`, `alpha/beta unfold`, `workspace_entry`, `cross_pass_mixer` の各解析勾配を中心有限差分（`eps=1e-3` FP32）と突き合わせ、相対誤差 **`< 1e-4`** を全モジュールで確認する。**T0 未達のまま学習は走らせない**。
2. **Gate T1（単一文書過学習テスト）**:
   - `thinking` 文書 1 本（`</think>` 含有）で `lr=5e-5` 30 steps を回し、`FKL`・`L39 rel_l2`・`Δlogp(</think>)` が壊れず単調低下し、NaN/Inf や VRAM 増加が発生しないことを確認する。
3. **Gate T2（本学習 Phase 1+2 & Step 0b 同一 24 文書検証）**:
   - `C13` / `C14`（および `LoopCD ω=0.15`）条件で §1.2 の全定量ゲート達成を計測。
4. **Gate T3（1M VRAM・DFly2・Step 0a 12 問確認）**:
   - 学習済み `ckpt` を既存の無改造 `strata-qsa27b` に渡して `1M VRAM`（`≥ 5 GiB` 空き）、`DFly2 mean_tau` 非劣化、Step 0a 12 問正答率向上を確認する。
5. **Gate T4（Stage 2 判定）**:
   - `ALL FKL < 0.030`, `8–16K < 0.035`, `|Δlogp(</think>)| ≤ 0.15`, `P2 < P1 < P0` のうち未達があれば §3.4 に従って Stage 2 (`w_dkv` LoRA) または Phase B5 を判断する。

### 8.2 レビューで特に検証・助言を得たい論点（Opus 5.5 向け）

1. **GDN の BF16 中間状態丸め（`k_gdn_seq`）に対する STE の数値安定性**: `W=512` の長窓 BPTT で GDN の勾配が爆発または消失しないか、BF16 チェックポイント間隔（16 step vs 8 step）および `g = exp(gate)` 勾配クリッピングの要否。
2. **Sparse MLA 疎マスクの固定＋窓内限定 (`[win_start..win_start+W)`)**: `16K` 疎選択で選択ブロックの大半がプロンプト側 `[0..win_start)` に落ちる場合、窓内 KV 勾配の寄与が希薄になりすぎないか（例：`q_proj`/`q_lat` と `o_proj`/`L39`/`mixer` だけ更新されれば十分機能するか、あるいはプロンプト末尾近傍の勾配を一部通すべきか）。
3. **MLA `u_f32` → `inv_rms` 経路の正確性と `w_kb_f16` 経由バックプロップ**: 推論側 [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) での実際の計算と §5.4 の記載に曖昧さ・抜けがないか。
4. **マルチパス混合 (`T=3` 70% / `T=2` 30%) の整合**: 同一 `ckpt` で `T=2` と `T=3` を兼務する際、`coda` と `pass_delta[0] / rem_delta[0]` が `T=2`（`pass=1` が最終パス）と `T=3`（`pass=1` が中間パス）で競合しないか。
5. **学習前チェック項目として抜けているエッジケース**: FP16 vs FP32 境界、FIFO ストリーミング同期、`MODEL_ADDITION_RULES.md` 上の落とし穴はないか。

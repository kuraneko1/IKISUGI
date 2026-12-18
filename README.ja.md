# IKISUGI

[English](README.md) | [日本語](README.ja.md) · [論文・アルゴリズム解説](docs/PAPERS.ja.md) ([English](docs/PAPERS.md)) · [クレジット](CREDITS.md) · [上流 Strata README](README_STRATA_UPSTREAM.md) · [ライセンス](LICENSE)

**IKISUGI** は **[Niko1221/Strata](https://github.com/Niko1221/Strata)**（MIT License）をベースにした、**単機 NVIDIA Volta (`sm_70`, Tesla V100 / PG500-216 32GB)** および最新 GPU 向けのネイティブ CUDA 推論エンジン＆WebUI です。**Qwen3.8-27B QSA v2**（48 層 Gated DeltaNet + 16 層 QSA v2 疎アテンション）および **QSA-MLA** を主対象に、**ネイティブ MTP (`blk.64`)**、**Tencent DFly2**、**FoRE 2 分岐木投機デコード**、**無学習ハイブリッド教師 GQA 置換**、および切断耐性のある **Obsidian Minimalist PWA WebUI** を統合しています。

> 上流 Strata のドキュメントは [`README_STRATA_UPSTREAM.md`](README_STRATA_UPSTREAM.md) と [`docs/paper/Strata-Paper.pdf`](docs/paper/Strata-Paper.pdf)、MIT ライセンスは [`LICENSE`](LICENSE) に保存されています。実装済みアルゴリズムの原典論文・研究トラックは **[`docs/PAPERS.ja.md`](docs/PAPERS.ja.md)**（[English](docs/PAPERS.md)）に詳しく整理しています。

---

## 主な到達点（単機 Tesla V100 32GB `sm_70`）

| 機能・シナリオ | 実測結果（V100 32GB 単機） | 備考・条件 |
| --- | --- | --- |
| **Volta `HMMA.884` プリフィル (`p=512` / `p=2048`)** | **750.8 tok/s**（`llama.cpp` 575.2 比 **+30.5%**）· **970.2 tok/s** | QSA v2 GQA, `ctx=32768`, `--chunk 1024`; 密 MLA `p=1024`: **930.9 tok/s** |
| **32K Greedy デコード (MLA B4)** | Plain **40.46** → DFly2 p5 **53.96** → **FoRE 1b 61.66** → MTP Q8 **67.59 tok/s** | 短文 GQA 時 `--mtp` 最大 **74.9 tok/s**; 全トークン **100% 完全一致** (`256/256`) |
| **多ドメイン 14 問平均 (`ctx=8192`)** | **55.75 tok/s**（`FoRE 1b`, Plain `40.43` 比 **1.38×**, 退避 **-72%**） | **70/70 実行**（`17,920/17,920` トークン）Plain とビット完全一致 |
| **256K 実充填・純 MLA (`FoRE 2a-mtp`)** | **48.69 tok/s**（空き VRAM `10.12 GiB`, `mtp1=0.77 ms`） | `prompt=256,000`, `ctx=262,144`, `blk.64` Sink+Window リング (`S=64, W=2048`) |
| **256K 実充填・Hybrid `top5_q8` (`FoRE 2a-mtp`)** | **50.20 tok/s**（空き VRAM `8.05 GiB`, `mean_tau=2.739`） | MLA 11 層＋教師 GQA `Q8_0` 5 層; `dev20 med_kl=0.00269`, Top-1 **100%** |
| **256K 実充填・Hybrid `top13_q8` (`FoRE 2a-mtp`)** | **53.18 tok/s**（空き VRAM `4.77 GiB`, `mean_tau=3.000`） | MLA 3 層＋教師 GQA `Q8_0` 13 層; `dev20 med_kl=0.00149`, Top-1 **100%** |
| **1M コンテキスト常駐 (`ctx=1,048,576`)** | **61.22 tok/s**（`FoRE 1b`, 空き `3.23 GiB`）· **57.8 tok/s**（`--serve` DFly2-Q8） | **7.88 KiB/tok** MLA KV (`Q4_0` `c_kv` + `Q8_0` `k_rope`) + `idx_k_pre` リング (`-3.98 GiB`) |
| **128K NIAH パスキー検索 (`130,087` tok)** | **100% hit**（`"84927105"`）、密対照と **32/32 完全一致** | スパース `top5_q8` は密 `dense_top5` 比でプリフィル **5.4×**・デコード **1.64×** 高速 |
| **Volta `sm_70` カーネル健全性** | **レジスタスピル 0 bytes**（全 `162/162` カーネル項目） | `compute-sanitizer`（`racecheck`/`synccheck`/`memcheck`）エラー **0** |

### ブランチ別機能対応表

| 機能グループ | `main` | `feat/fore-mtp-dfly2` | `feat/262k-accuracy-speed` |
| --- | :---: | :---: | :---: |
| Volta `HMMA.884` GDN/Attn プリフィル、QSA v2、ネイティブ MTP (`blk.64`)、DFly2-Q8、ネイティブ QSA-MLA (`7.88 KiB/tok`)、可変ランク `{256,384,512}`、`1M`、`--serve` | 対応 | 対応 | 対応 |
| GPU 無損失投機サンプリング、Split-K=32 WMMA MLA (`256/384/512`)、永続インデクサデコード＆長文 CUDA Graph | — | 対応 | 対応 |
| **IKISUGI Obsidian Minimalist PWA WebUI**（`/api/jobs*`、Web Push、テレメトリ曲線、`start_ikisugi_webui.sh`） | — | 対応 | 対応 |
| Phase 0 MTP KV 量子化／Flash-Decode・**FoRE 2 分岐木 (`1a/1b/2a/2a-mtp`)** | — | 対応 | 対応 |
| Phase 1–3 **GDN 完全 FP32 化**・**Index Pin548**・**`blk.64` Sink+Window リング**・**Sampled `RRSw2`**・**無学習 Hybrid 教師 GQA (`--teacher-gguf`, `--gqa-layers`)**・`--dense-layers` | — | — | 対応 |

---

## 1. 推論エンジン設計と主要機能 (`strata-qsa27b`)

実装ソース: [`engine/src/qsa27b/qsa27b_engine.cu`](engine/src/qsa27b/qsa27b_engine.cu)、[`engine/src/qsa27b/qsa27b_kernels.cuh`](engine/src/qsa27b/qsa27b_kernels.cuh)、[`engine/src/qsa27b/dfly2_drafter.cuh`](engine/src/qsa27b/dfly2_drafter.cuh)。

### Volta (`sm_70`) Tensor Core プリフィル＆低遅延デコード
- **チャンク化 Tensor Core GDN プリフィル (`HMMA.884`)**: 48 層の GDN に対し、`wmma::mma_sync` を用いた 16 トークンチャンク WY 再帰（`192`-CTA）＋並列 4-tap Conv1D / SiLU / QK-L2Norm を実行。
- **密・疎 Flash-MLA プリフィル**: `cublasGemmStridedBatchedEx` FP16 Tensor Core 密因果プリフィル（`p0 + T <= 2052`）、Volta WMMA 共有 KV 密 MLA プリフィル（`PP1024` **930.9 tok/s**）、共有 KV 疎 Flash-MLA プリフィル、タイル化インデクサスコアリングを搭載。
- **低遅延デコード＆検証 (`T=1..8`)**: Fork F4 Interleaved MMVQ（`native_mmvq_il`, 既定 `STRATA_SM70_TABLE=1`）、融合 `SwiGLU + Q8_1`（デコード）／`SwiGLU -> FP16`（プリフィル）、層跨ぎ `Add + RMSNorm` 融合、オプトイン `HMMA.884` 検証 GEMM (`--hmma`)、Split-K=32 共有 KV WMMA MLA (`256/384/512`)、160-CTA 永続インデクサデコードを実装。
- **GDN 状態精度と非同期オーバーラップ**:
  - `main` / `feat/fore-mtp-dfly2`: BF16 線形 GDN 状態（`72 MB`）＋ FP32 内部再帰＋`__ldcs` ストリーミング読込＋次ラウンドのドラフト裏に回す非同期 `st_gdn` コミット。
  - `feat/262k-accuracy-speed` (Phase 1): 128K〜262K 超長文での BF16 丸めドリフトを根絶するため、GDN 状態を **完全 FP32 化**（合計 `144 MiB` = `3.00 MiB/層`、文脈長非依存）しつつスピル `0` を維持。
- **短・長文 CUDA Graph キャプチャ**: デコード／検証 (`T=1..8`) および 2K 超コンテキストの DFly2 MLA バックボーン／スロット実行まで CUDA Graph 化（`graph_dec_long`, `graph_ver_long`, `graph_bb_mla`, `graph_slot_mla`）。

### ネイティブ QSA-MLA と単機 32GB V100 での 1M 常駐
- **ネイティブ QSA-MLA (`dr=4`)**: QSA 16 層を層別可変ランク（`{256, 384, 512}`, 例: 平均ランク `384.0`）の MLA に圧縮し、量子化前の **Exact FP32 KNorm** (`mla_k_inv_rms`) を厳密に保持。
- **役割分離型 KV 量子化**: 内容潜在 `c_kv`（既定 `Q4_0`、または `--mla-kv-q8` で `Q8_0`）と回転位置鍵 `k_rope`（既定 `Q8_0`、`--mla-krope-fp16` 切替可）を分離量子化し、MLA KV を **`7.88 KiB/tok`**（16 層 `262,144` トークンで **`1.97 GiB`**）まで圧縮。
- **`idx_k_pre` リングバッファ**: 全文脈インデクサ事前鍵をリング化し、`ctx=1M` 時に **`-3.98 GiB`** の VRAM を削減。

### 262K 長文精度回復＆無学習 Hybrid 教師 GQA (`feat/262k-accuracy-speed`)
- **QSA インデクサ加算ピン留め (`Pin548`)**: **Sink `4` ブロック (`16` tok)** ＋ **直近 `32` ブロック (`128` tok)** ＋ **Top-`512` 内部ブロック** を排他加算ピン留め＋直近優先タイブレーク（`--idx-pin-sink`, `--idx-pin-recent`, `--no-idx-pin`）。128K NIAH でピンなし時に発生していた `<|im_start|>` 8 連発スタターを完全に解消。
- **`blk.64` MTP Sink+Window リング (`S=64, W=2048`)**: ネイティブ MTP (`blk.64`) の KV を固定 `2,120` スロットのリングへ置換（`4.40 MiB` 定数、`StateCheckpoint` 統合済みで `--serve RESUME` 完全対応）。256K 時の `mtp1` レイテンシを `11.88 ms → 0.72–0.77 ms`（**15.4× 高速化**）に短縮し、`256K` で **`+420 MiB`**（`1M` 換算で **`+2.12 GiB`**）を回収。
- **無学習 Hybrid 教師 GQA 置換 (`--teacher-gguf`)**: ロード時に感度上位の QSA 層を教師 GQA GGUF へ差し戻し（既定 `Q8_0/Q8_0`、`--gqa-kv-fp16|q8|k8v4|q4` 対応、スピル 0）。組み込みプリセット：
  - `top3` (`27,47,35`), `top5` (`27,47,35,43,31`), `top6` (`27,47,35,43,31,63`), `top8` (`27,47,35,43,31,39,63,23`), `top13` / `non-dfly2`（DFly2 ペア層 `51,55,59` を除く全 13 QSA 層）, `all`。
- **検証用密アテンション切替 (`--dense-layers`)**: 指定 QSA 層の密アテンション強制フラグ。256K 実測によりスパース版がプリフィル **5.4×〜9.59×**・デコード **1.64×〜2.81×** 高速かつ 128K NIAH で 32/32 完全一致することを確認し、スパース一択を確定。

### 無損失投機的デコード群
- **ネイティブ Qwen3.8 MTP (`blk.64`, `--mtp`, `--mtp-k 1..5`)**: 外部ファイル不要（`Q6_K/Q8_0` `+330 MB`、`--mtp-kv-q8|k8v4|q4|fp16`）、Split-K=64 Flash-Decode、厳密な `mtp_kv_only` 同期。
- **Tencent DFly2 (`--dfly2`, `--dfly2-q8|q4|q4k`)**: 層 `51/55/59` のターゲット疎 KV・Top-k インデックス共有（専用 KV ゼロ・プリフィルゼロ）、ロード時 `Q8_0` 量子化（`2.62 → 1.39 GiB`）、48K ドラフト語彙ショートリスト（`--draft-vocab-file` / `--draft-vocab`）、`hy4_spec` 適応コントローラ＋指数バックオフ（`--no-adaptive-spec`）、DSpark 閾値（`--draft-thresh`）。
- **FoRE 2 分岐木投機デコード (`--fore`, `--fore-mode 1a|1b|2a|2a-mtp`)**:
  - `1b`: `blk.64` MTP-1 で 1 語目精度を底上げし（14 問全体で退避 **-72%**）、スロット `2..γ` を DFly2 で並列生成。
  - `2a` / `2a-mtp`: `p1 < --fore-fork-p1` (`0.65`) かつ `p2 >= --fore-fork-p2` (`0.15`) 時に第 2 枝へ分岐（`--fore-vis`・`--fore-mtp-shortlist` 対応）。
  - **Sampled 無偏検証 (`RRSw2`)**: 非分岐時は線形高速パス、分岐時は非復元逐次棄却サンプリング **`RRSw2`**（`--fore-sampled-fork-p1`, 既定 `0.0f`）を使用し、Greedy / Sampled 双方で無損失を実現。
  - 単体セルフテスト: `--fore-self-test`（16 フェーズ）および `--rrsw-self-test`（5 レジーム）。

### 常駐 `--serve` モード
- [`terminal/serve/server.py`](terminal/serve/server.py) から利用される行指向プロトコル：
  - `StateCheckpoint`（最大 8 スナップショット）によるプレフィックス再利用と `blk.64` リングラップ越えの `RESUME <pos>`。
  - リクエスト毎サンプリング制御（`temperature`, `top_p`, `top_k`, `min_p`, `penalty_repeat`, `penalty_freq`, `penalty_present`, `penalty_last_n`, `seed`）。
  - 教師 KL/NLL 精密評価用の `LOGITS <out_path> <token_ids>` コマンド。

---

## 2. IKISUGI Obsidian Minimalist PWA WebUI & API サーバー

`feat/fore-mtp-dfly2`（および `feat/262k-accuracy-speed`）で利用可能。[`terminal/serve/server.py`](terminal/serve/server.py) ＋ [`ikisugi.js`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/web/ikisugi.js) ＋ [`bg_jobs.py`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/bg_jobs.py) ＋ [`webpush.py`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/webpush.py) ＋ [`sw.js`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/web/sw.js) で構成されています。

### WebUI の主な特徴
- **Obsidian Minimalist UI**: ダーク基盤（`#09090b` 背景、`#111114` サーフェス、`#34d399` エメラルド、`#38bdf8` シアン）にライトテーマ切替、フロストガラスヘッダー、モバイル下部タブバー（`Chat`, `Jobs`, `Monitor`, `Settings`）、10 言語ロケール（`de`, `en`, `es`, `fr`, `he`, `ja`, `ko`, `pt`, `ru`, `zh`）を搭載。
- **チャット機能**: 思考強度セレクタ（`Off` / `Low` / `Medium` / `High`）、折りたたみ式 Thinking 表示、オフライン数式レンダリング、ファイル添付、メッセージ編集／巻き戻し、チャット一覧＆Markdown 入出力、MCP ツール連携。
- **切断耐性のあるサーバー側バックグラウンド推論 (`/api/jobs*`)**:
  - WebUI からの送信は `POST /api/jobs` に投入され、`GET /api/jobs/<id>/stream?after=<seq>` で **最大 8,192 イベントの SSE リプレイリング** 経由で配信（状態は `IKISUGI_STATE_DIR/jobs/` に永続化、既定最大 50 ジョブ保持）。
  - ブラウザのタブを閉じても、スマホ画面をロックしても、Wi-Fi が切れても **推論はサーバー上で完走** し、再接続時に正確なシーケンス番号から自動復帰します。**Jobs** タブでは稼働状況・Thinking・生成ログ・速度・経過時間を監視可能。
  - 外部クライアント向けの `/v1/chat/completions`, `/v1/responses`, `/v1/messages` は従来通り **切断時即キャンセル** を維持し、GPU リソースの浪費を防止。
- **リアルタイム SVG テレメトリ曲線＆Monitor (`/api-monitor`, `/metrics/prometheus`)**:
  - **インタラクティブ SVG テレメトリ曲線** で `Decode tok/s`, `Prefill tok/s`, `GPU Load %`, `VRAM GB`, `Temp °C`, `Power W` を切り替え表示（`EMA Off / 5 / 15` 平滑化・ツールチップ付き）。
  - **コンテキスト充填ゲージ**（`Cached` / `Reading` / `Answer` / `Free`）、直近リクエスト表、会話キャッシュメモリ表示、Prometheus メトリクスを提供。
- **PWA 対応＆RFC 8291/8292 Web Push 通知**:
  - `/manifest.webmanifest`, `/site.webmanifest`, `/sw.js`（静的シェルキャッシュ＋通知クリック時ジョブ遷移）、`/icon-192.png`, `/icon-512.png`, `/favicon.svg`、および iOS Safari ホーム画面追加ガイドを同梱。
  - オプションの暗号化 **Web Push**（`aes128gcm` + `VAPID ES256`, `/api/push/*`）によりバックグラウンド完了／エラーを端末へ通知可能（`cryptography` 未導入環境でも `supported: false` として安全に縮退動作）。

### HTTP / API エンドポイント一覧

| エンドポイント | 用途 |
| --- | --- |
| `/v1/chat/completions`, `/v1/responses`, `/v1/models` | OpenAI 互換チャット・Responses・モデル一覧（切断時キャンセル） |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic 互換 Messages・トークン数計測（切断時キャンセル） |
| `/api/jobs`, `/api/jobs/<id>`, `/api/jobs/<id>/stream`, `.../cancel`, `.../delete` | 永続バックグラウンド推論ジョブ管理・SSE シーケンスリプレイ |
| `/api/push/vapid-key`, `subscribe`, `prefs`, `clear-all`, `test` | Web Push VAPID 公開鍵・購読登録・通知設定 |
| `/health`, `/status`, `/v1/status`, `/v1/telemetry`, `/metrics`, `/metrics/prometheus`, `/api-monitor` | ヘルスチェック (`app: "ikisugi"`, `background_jobs: true`)・GPU テレメトリ・Prometheus |
| `/v1/load`, `/v1/unload`, `/v1/vram`, `/slots`, `/settings`, `/config`, `/api/expert-heat` | エンジンロード制御・会話キャッシュスロット・設定編集・エキスパートヒートマップ |

### WebUI 起動スクリプト

[`scripts/start_ikisugi_webui.sh`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/scripts/start_ikisugi_webui.sh)（`feat/fore-mtp-dfly2` / `feat/262k-accuracy-speed`）により、既存サーバーに影響を与えず分離ポートで起動できます：

```bash
./scripts/start_ikisugi_webui.sh \
  --config path/to/ikisugi-qsa27b-config.json \
  --port 8081 \
  --gpu 0 \
  --no-api-key
```

主なオプション：`--config`, `--port`（既定 `8081`）, `--gpu`（`CUDA_VISIBLE_DEVICES`, 既定 `0`）, `--host`（既定 `0.0.0.0`）, `--python`, `--state-dir`（既定 `~/.cache/ikisugi-webui`）, `--no-api-key`, `--public`（`cloudflared` クイックトンネル）, `--stop`。起動時に Local / LAN / Tailscale / MagicDNS / Tailscale HTTPS のアクセス URL を自動検出して表示します。

---

## 3. 実測ベンチマーク・評価データ

以下の数値はすべて **単機 NVIDIA Tesla V100-PCIE-32GB / Tesla PG500-216 32GB (`sm_70`)** 上の **Qwen3.8-27B QSA v2**（`UD-Q4_K_M`, 48 GDN + 16 QSA 層 + ネイティブ `blk.64` MTP）による実測値です。

### 3.1 ベースライン プリフィル＆デコード vs `llama.cpp`（QSA v2 GQA, `ctx=32768`）

| 指標 | `llama.cpp` (QSA v2, MTP OFF) | IKISUGI (`strata-qsa27b`, DFly2 OFF) | 差分 |
| :--- | :--- | :--- | :--- |
| **プリフィル `p=512`** | 575.2 tok/s | **750.8 tok/s** (`681.9 ms`) | **+30.5%** |
| **プリフィル `p=2048` (`--chunk 1024`)** | — | **970.2 tok/s** (`2,110.9 ms`) | — |
| **デコード (短文, `T=1`)** | 36.21 tok/s | **38.20 tok/s** | **+5.5%** |
| **デコード (`--dfly2`, Phase 4 ckpt)** | — | **42.66 平均 / 最大 53.32 tok/s** (`tau=3.00`) | **+12% 平均 / +40% 最大** |
| **デコード (`--mtp-k 3`, 内蔵 `blk.64`)** | — | **57.08 平均 / 最大 67.53 tok/s** (`tau=3.58`) | **+51% 平均 / +78% 最大** |

<details>
<summary>6 プロンプト投機デコード比較 (QSA v2 GQA, ctx=8192, Tesla PG500-216 sm_70)</summary>

| プロンプト | Plain デコード | DFly2 (Phase 4) | 内蔵 MTP (`k=2`) | 内蔵 MTP (`k=3`) |
| :--- | :---: | :---: | :---: | :---: |
| **Code (BinSearch 128t)** | 38.04 tok/s | 53.32 (`tau=3.00`) | 65.33 (`tau=2.84`) | **67.53 tok/s** (`tau=3.58`, **1.78x**) |
| **Math (`<think>` 96t)** | 38.15 tok/s | 48.34 (`tau=2.85`) | 59.23 (`tau=2.75`) | **61.49 tok/s** (`tau=3.38`, **1.61x**) |
| **Reasoning Prime (`<think>` 96t)** | 37.94 tok/s | 39.02 (`tau=1.67`) | 55.39 (`tau=2.31`) | **55.45 tok/s** (`tau=2.62`, **1.46x**) |
| **Japanese Tech (NoThink 128t)** | 37.66 tok/s | 37.36 (`tau=1.42`) | **46.90 tok/s** (`tau=1.98`, **1.25x**) | 45.31 (`tau=2.04`) |
| **Japanese Python (NoThink 128t)** | 37.86 tok/s | 39.71 (`tau=1.72`) | 54.99 (`tau=2.37`) | **55.39 tok/s** (`tau=2.69`, **1.46x**) |
| **Japanese Culture (`<think>` 128t)** | 37.89 tok/s | 38.22 (`tau=1.63`) | 55.92 (`tau=2.33`) | **57.31 tok/s** (`tau=2.63`, **1.51x**) |
| **6 問平均** | **37.92 tok/s** | **42.66 tok/s (1.12x)** | **56.29 tok/s (1.48x)** | **57.08 tok/s (1.51x)** |

</details>

### 3.2 FoRE 多ドメイン 14 問ベンチマーク（QSA-MLA B4, `ctx=8192`, Greedy `n=256`）

`feat/fore-mtp-dfly2` に収録（[`2026-12-02-v100-fore-mtp-dfly2`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/README.md) · [`domain_summary.csv`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/domain_summary.csv)）：

| ドメイン（問数） | Plain | DFly2 p4 Q8 | DFly2 p5 Q8 | **FoRE 1b (p5)** | FoRE 2a-mtp (p5) | FoRE 2a (p5) | `FoRE 1b` vs `p5` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ja_think` (3) | 40.44 | 43.55 (`1.581`) | 44.44 (`1.650`) | **50.04** (`1.946`) | 49.43 (`1.932`) | 48.36 (`2.001`) | **+12.6%** |
| `math_think` (2) | 40.43 | 50.06 (`2.014`) | 53.27 (`2.143`) | **58.91** (`2.421`) | 57.41 (`2.444`) | 55.10 (`2.409`) | **+10.6%** |
| `code_think` (3) | 40.45 | 54.85 (`2.194`) | 59.31 (`2.461`) | **62.01** (`2.582`) | 61.30 (`2.649`) | 59.63 (`2.646`) | **+4.6%** |
| `en_think` (3) | 40.42 | 43.28 (`1.531`) | 45.32 (`1.665`) | **49.93** (`1.876`) | 49.83 (`1.949`) | 46.07 (`1.898`) | **+10.2%** |
| `ja_nothink` (2) | 40.45 | 46.20 (`1.661`) | 45.20 (`1.664`) | **54.23** (`2.058`) | 44.79 (`1.681`) | 45.70 (`1.865`) | **+20.0%** |
| `ja_python` (1) | 40.41 | 54.03 (`2.108`) | 64.11 (`2.685`) | **68.27** (`2.865`) | 58.39 (`2.495`) | 62.68 (`2.723`) | **+6.5%** |
| **OVERALL (14)** | **40.43** (`1.000`) | **47.97** (`1.812`) | **50.59** (`1.973`) | **55.75** (`2.217`) | **53.18** (`2.167`) | **51.89** (`2.208`) | **+10.2%** (`1.38×`) |

- 括弧内は `mean_tau`。**14 問合計退避トークン数**：`DFly2 p4` `1,198` → `DFly2 p5` `1,059` → `FoRE 1b (p5)` **`298`**（**`-72%` 削減**）。
- **Greedy 完全一致検証**：全 **70/70 実行**（`17,920/17,920` トークン）で Plain とビット完全一致。

### 3.3 コンテキスト長スケーリング（`32K` → `64K 実充填` → `1M 確保`, QSA-MLA B4）

[`runs_longctx.csv`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv) に収録（`feat/fore-mtp-dfly2`, 原則 `p5` ドラフター・`Plain` と `MTP Q8` は `p4` 系列測定値）：

| シナリオ | Plain | MTP Q8 | DFly2 p4 | DFly2 p5 | **FoRE 1b (p5)** | **FoRE 2a-mtp (p5)** | FoRE 2a (p5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **32K Greedy** (`n=256`) | 40.46 | **67.59** (`3.263`) | 50.74 (`2.000`) | 53.96 (`2.247`) | **61.66** (`2.583`) | **61.63** (`2.612`) | 57.04 (`2.557`) |
| **32K Sampled** (`T=1.0`, `n=256`) | 40.24 | **64.19** (`3.413`) | 44.65 (`1.873`) | 47.83 (`2.179`) | **57.83** (`2.695`) | 53.15 (`2.583`) | 48.04 (`2.521`) |
| **64K 実充填** (`65,536 tok`, `n=32`) | 37.10 | 31.10 (`2.083`) | 47.18 (`2.214`) | **50.73** (`2.385`) | 41.93 (`2.357`) | 43.77 (`2.538`) | — |
| **1M 確保** (`ctx=1,048,576`, `n=64`) | — | — | 48.34 (`2.043`) | 49.94 (`2.286`) | **61.22** (`2.783`) | **60.65** (`2.783`) | 55.36 (`2.783`) |

- **1M メモリ余力（単機 V100 32GB）**：`DFly2` が **`5.72 GiB` 空き**、Phase 0 FoRE（MTP 密 KV 込み）で **`3.23 GiB` 空き**（Phase 1 の `blk.64` リング導入により `1M` 時にさらに `+2.12 GiB` 回収可能）。
- **64K クロスオーバー知見**：`blk.64` リング無効時は 65K dense スキャンが `13.59 ms` かかるため、`DFly2 p5` (`50.73 tok/s`) が `MTP Q8` (`31.10 tok/s`)・`FoRE 2a-mtp` (`43.77 tok/s`) を上回る逆転現象を実測で確認しました。

### 3.4 256K 実充填ベンチマーク＆VRAM マトリクス (`ctx=262,144`, `prompt=256,000`)

`feat/262k-accuracy-speed` の `docs/bench-results/2026-12-02-v100-262k-accuracy-speed/` に収録：

| 実験 / 構成 | プリフィル (ms) | デコード (tok/s) | `mean_tau` | post-DFly2 VRAM 空き | `mtp1` / `sum` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `[P0-1]` Plain MLA (`n=16`) | 299,143.5 (`862.41 tok/s` GPU) | 31.60 (`32.77` GPU T1) | — | `12.46 GiB` (DFly2 なし) | — |
| `[P0-2]` DFly2 p5 Q8 (`n=64`) | 281,197.5 | 54.76 | 3.048 (`43/65`) | `10.66 GiB` | `— / 53.91` |
| `[P0-4]` FoRE `2a-mtp` (Phase 0 基準) | 282,885.7 | 47.02 | 3.100 (`42/60`) | `9.71 GiB` | `11.88 / 65.16` |
| `[P1]` FoRE `1b` (`blk.64` リング + `48k_v2`) | 285,601.5 | 44.15 | 2.391 (`32/59`) | **`10.12 GiB`** | **`0.76`** / `51.49` |
| `[P1]` **FoRE `2a-mtp` (`blk.64` リング + `48k_v2`)** | 285,282.9 | **48.69** | 2.520 (`38/62`) | **`10.12 GiB`** | **`0.77`** / `51.67` |
| `[P3]` `base_mla_2a_mtp` (`--draft-vocab 48128`) | 285,696.2 | 44.48 | 2.391 (`32/54`) | `10.12 GiB` | `0.72 / 50.99` |
| `[P3]` **`hybrid_top5_q8_2a_mtp`**（バランス推奨） | 326,661.2 | **50.20** | **2.739** (`40/63`) | **`8.05 GiB`** | **`0.72`** / `54.47` |
| `[P3]` `hybrid_top5_fp16_2a_mtp` | 321,719.5 | 50.65 | 2.739 (`40/62`) | `5.71 GiB` | `0.72 / 53.98` |
| `[P3]` **`hybrid_top8_q8_2a_mtp`** | 350,151.0 | **52.19** | **2.864** (`41/60`) | **`6.88 GiB`** | `0.76 / 54.76` |
| `[P3]` **`hybrid_top13_q8_2a_mtp`**（最高精度・最速） | 391,489.7 | **53.18** | **3.000** (`42/60`) | **`4.77 GiB`** | **`0.72`** / `56.32` |
| `[P3]` `hybrid_top5_q8_dense_top5_2a_mtp` | 3,132,217.6 | 17.86 | 2.619 (`34/54`) | `8.05 GiB` | `0.77 / 141.78` |

- `hybrid_top5_q8_2a_mtp` は 256K 実行で `hybrid_top5_fp16_2a_mtp` と **64/64 トークン完全一致** のまま **`2.34 GiB`** の VRAM を節約。
- スパース版 `hybrid_top5_q8_2a_mtp` は密版 `dense_top5` に比べ **プリフィル 9.59×・デコード 2.81× 高速**。

### 3.5 `dev20` 教師比精度評価（5 ドメイン × 4 問, `--serve LOGITS`）

参照基準：`teacher_ref`（教師 GQA 16 層 FP16/FP16、`mean_nll = 0.89117`）。`feat/262k-accuracy-speed` の `docs/bench-results/2026-12-02-v100-262k-accuracy-speed/dev20_summaries.json` に収録：

| 構成 | `mean_kl` | `median_kl` | `max_kl` | Top-1 一致 | `mean_nll` | `recall` KL | `en_web` KL | `ja_sft` KL | `thinking` KL | `code_agent` KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_all16_fp16`（検算） | **0.00000** | **0.00000** | **0.00000** | **100.00%** | 0.89117 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `mla_q4_q8`（純 MLA 既定） | 0.03384 | 0.01034 | 0.38584 | 100.00% | 0.93514 | 0.10055 | 0.00787 | 0.01051 | 0.02953 | 0.02074 |
| `mla_q8_fp16` | 0.03904 | 0.00964 | 0.51572 | 100.00% | 0.91625 | 0.13393 | 0.00720 | 0.00947 | 0.02540 | 0.01918 |
| `hybrid_top3_q8` (`27,47,35`) | 0.02744 | 0.00591 | 0.39634 | 100.00% | 0.89459 | 0.10328 | 0.00633 | 0.00560 | 0.00882 | 0.01315 |
| **`hybrid_top5_q8`** (`+43,31`) | 0.03450 | **0.00269** | 0.57723 | **100.00%** | 0.88688 | 0.14700 | 0.00343 | 0.00250 | 0.00604 | 0.01351 |
| `hybrid_top5_fp16` | 0.03240 | 0.00277 | 0.54489 | 100.00% | 0.89102 | 0.13914 | 0.00331 | 0.00238 | 0.00589 | 0.01130 |
| `hybrid_top6_q8` (`+63`) | 0.03859 | 0.00209 | 0.63080 | 95.00% | 0.89249 | 0.15986 | 0.00848 | 0.00167 | 0.00832 | 0.01464 |
| **`hybrid_top8_q8`** (`+39,23`) | **0.02588** | **0.00245** | 0.41261 | **100.00%** | 0.85740 | 0.10533 | 0.00371 | 0.00151 | 0.00855 | 0.01028 |
| **`hybrid_top13_q8`** (非 DFly2 全 13 層) | **0.02076** | **0.00149** | **0.31265** | **100.00%** | 0.85693 | **0.07964** | 0.00627 | 0.00192 | 0.00697 | **0.00899** |
| `hybrid_top13_k8v4` | 0.02905 | 0.00126 | 0.43488 | 95.00% | 0.85638 | 0.11084 | 0.00656 | 0.00161 | 0.00730 | 0.01894 |

- `Q8_0/Q8_0` (`top5_q8`) は `FP16/FP16` とほぼ同精度（`med_kl` `0.00269` vs `0.00277`, Top-1 とも 100%）でメモリ半減。一方 `K8V4` は `recall` ドメインで Top-1 が 75% に落ちるため `Q8_0/Q8_0` を既定採用。

### 3.6 128K NIAH パスキー検索＆32K Sampled `RRSw2` パリティ (`feat/262k-accuracy-speed`)

<details>
<summary>128K NIAH 検索・品質 (prompt=130,087, ctx=140,000, n=32, 正解 "84927105")</summary>

| フェーズ / 構成 | プリフィル (ms) | デコード (tok/s) | Passkey Hit | 出力状態・密対比 |
| --- | ---: | ---: | :---: | --- |
| Phase 0 Baseline（ピンなし・BF16 GDN） | 140,408.1 | 36.16 | `true` | パスキー後、正常継続 |
| Phase 1 `--no-idx-pin`（ピンなし・FP32 GDN） | 141,145.3 | 36.09 | `true` | **`<|im_start|>` を 8 回連続スタター** |
| Phase 1 `Pin548`（既定ピン・FP32 GDN） | 141,663.0 | 35.91 | `true` | スタター解消（整った応答） |
| Phase 3 **`hybrid_top5_q8`（スパース）** | **162,342.5** | **34.83** | **`true`** | **`dense_top5` と全 32 トークン完全一致** |
| Phase 3 `hybrid_top13_q8`（スパース） | 195,227.1 | 33.17 | `true` | パスキー抽出後、正常な思考・応答 |
| Phase 3 `hybrid_top5_q8_dense_top5`（top5 密） | 875,875.6 | 21.25 | `true` | **プリフィル 5.4×・デコード 1.64× 低速**、出力 32/32 一致 |

</details>

<details>
<summary>32K Sampled FoRE 比較 (T=1.0, top_k=20, top_p=0.95, seed=42, n=256)</summary>

| フェーズ | モード | 速度 (tok/s) | `mean_tau` (acc) | forks / hits / `b_bonus` | sum (ms) | 備考 |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Phase 0 | `1b` | 58.07 | 2.656 (`159/286`) | `0 / 0 / 0` | 45.65 | 線形基準 |
| Phase 0 | `2a-mtp`（修正前） | 53.23 | 2.546 (`150/309`) | `12 / 5+4 / 5` | 47.20 | `1b` 比 `-8.3%` |
| Phase 2 | **`1b`** | **56.32** | 2.600 (`152/280`) | `0 / 0 / 0` | 45.40 | 非分岐線形 |
| Phase 2 | **`2a-mtp`** (`fork_p1=0.0` 既定) | **56.33** | 2.600 (`152/280`) | **`0 / 0 / 0`** | 45.40 | **`1b` と 256/256 完全一致・同速** |
| Phase 2 | `2a` (`RRSw2`) | 45.30 | 2.287 (`112/297`) | `13 / 3+4 / 5` | 48.34 | 無偏 `RRSw2` 検証 |
| Phase 2 | `2a-mtp --fore-sampled-fork-p1 0.65` | 52.87 | 2.600 (`152/315`) | `12 / 8+1 / 1` | 48.50 | 無偏 `RRSw2` 分岐オン |

</details>

<details>
<summary>セルフテスト・完全一致検証サマリー</summary>

- **コンパイラスピル検査 (`sm_70`)**: Phase 3 全 **162/162** カーネル項目（Phase 2 は `153/153`）で `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`。
- **`--rrsw-self-test`**: **5 / 5 レジーム PASS**（`V=8192/248320`, 理論 TV `<= 1.57e-08 < 1e-6`, 実測 TV `<= 0.00317 < 0.005`, `oob=0`）。
- **`--fore-self-test`**: **5 構成 × 16 フェーズ PASS**（`pure_mla`, `hybrid_top5_q8`, `hybrid_top5_fp16`, `mla_dense_top5`, `hybrid_top5_q8_dense_top5` / `pos 64..67, 2046..2049, 2190..2195`）。
- **`--serve RESUME` 一致検証**: Greedy リングラップ越え (`2250 → 2300`) **32/32 完全一致**、Sampled (`T=1.0, top_k=20, top_p=0.95, seed=42`, `--no-adaptive-spec`) **全 5 モード `16/16` 完全一致**。

</details>

---

## 4. ビルド・CLI プリセット・使い方 (`sm_70`)

### ソースビルド

> **Volta 環境の注意:** CUDA 13 は `sm_70` サポートを廃止しているため、Tesla V100 / PG500-216 向けビルドには **CUDA 12.x**（12.8 / 12.9 で検証済み）が必要です。詳細は [`docs/NVIDIA_V100.md`](docs/NVIDIA_V100.md) を参照してください。

```bash
cmake -S engine -B engine/build-sm70 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build engine/build-sm70 --target strata-qsa27b -j$(nproc)
```

### 実用 CLI プリセット

1. **基本 QSA v2 ベンチマーク (`main`)**
   ```bash
   ./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --ctx 32768 --bench-pp 2048 --bench-tg 64
   ```
2. **内蔵 MTP 投機デコード（外部ファイル不要、`+330 MB` 重み）**
   ```bash
   ./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --mtp-k 3 --ctx 32768 --tokens 9707 -n 128 --profile
   ```
3. **256K バランス推奨 Hybrid（`top5` `Q8_0` + FoRE `2a-mtp` — `50.20 tok/s`, 空き `8.05 GiB`, `feat/262k-accuracy-speed`）**
   ```bash
   CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
     -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf \
     --teacher-gguf Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf \
     --gqa-layers top5 --gqa-kv-q8 \
     --fore --fore-mode 2a-mtp \
     --dfly2 dfly2-p5/best.safetensors --dfly2-q8 \
     --draft-vocab-file draft_vocab_48k_v2.txt \
     --ctx 262144
   ```
4. **256K 最高精度 & 最速 Hybrid（`top13` `Q8_0` + FoRE `2a-mtp` — `53.18 tok/s`, 空き `4.77 GiB`, `feat/262k-accuracy-speed`）**
   ```bash
   CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
     -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf \
     --teacher-gguf Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf \
     --gqa-layers top13 --gqa-kv-q8 \
     --fore --fore-mode 2a-mtp \
     --dfly2 dfly2-p5/best.safetensors --dfly2-q8 \
     --draft-vocab-file draft_vocab_48k_v2.txt \
     --ctx 262144
   ```
5. **純 MLA 最小 VRAM / 1M コンテキスト（256K 時 空き `10.12 GiB` / `1M` 常駐）**
   ```bash
   CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
     -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf \
     --dfly2 dfly2-p5/best.safetensors --dfly2-q8 \
     --draft-vocab-file draft_vocab_48k_v2.txt \
     --ctx 1048576 --tokens 9707 -n 64 --profile
   ```
6. **セルフテスト（`feat/fore-mtp-dfly2` / `feat/262k-accuracy-speed`）**
   ```bash
   ./engine/build-sm70/strata-qsa27b --rrsw-self-test
   ./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf --ctx 8192 --fore-self-test
   ```

<details>
<summary>CLI フラグ一覧 (strata-qsa27b)</summary>

| カテゴリ | フラグ |
| --- | --- |
| **モデル・基本制御** | `-m / --model`, `--ctx / --max-context`, `--chunk`, `--tokens`, `--tokens-file`, `-n`, `--serve`, `--dump-logits` |
| **MLA・KV 量子化** | `--mla-kv-q8` (`Q8_0` `c_kv`; 既定 `Q4_0`), `--mla-krope-q8` (既定), `--mla-krope-fp16` |
| **Hybrid 教師 GQA (`feat/262k-accuracy-speed`)** | `--teacher-gguf`, `--gqa-layers top3\|top5\|top6\|top8\|top13\|all\|<csv>`, `--gqa-kv-fp16\|q8\|k8v4\|q4`, `--dense-layers` |
| **インデクサ・リング (`feat/262k-accuracy-speed`)** | `--idx-pin-sink 4`, `--idx-pin-recent 32`, `--no-idx-pin`, `--mtp-ring-sink 64`, `--mtp-ring-win 2048`, `--no-mtp-ring` |
| **内蔵 MTP・DFly2** | `--mtp`, `--mtp-k 1..5`, `--mtp-kv-q8\|k8v4\|q4\|fp16`, `--dfly2`, `--dfly2-q8\|q4\|q4k`, `--draft-vocab`, `--draft-vocab-file`, `--draft-thresh`, `--no-adaptive-spec` |
| **FoRE 木デコード (`feat/fore-mtp-dfly2+`)** | `--fore`, `--fore-mode 1a\|1b\|2a\|2a-mtp`, `--fore-vis`, `--fore-mtp-shortlist`, `--fore-fork-p1`, `--fore-sampled-fork-p1`, `--fore-fork-p2`, `--fore-self-test`, `--rrsw-self-test` |
| **サンプリング・計測** | `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--penalty-repeat`, `--penalty-freq`, `--penalty-present`, `--penalty-last-n`, `--seed`, `--hmma`, `--gemm-t`, `--profile`, `--profile-detail`, `--bench-pp`, `--bench-tg` |

</details>

---

## 5. 論文・クレジット・ロードマップ

- **論文・アルゴリズム解説**: [`docs/PAPERS.ja.md`](docs/PAPERS.ja.md)（[English](docs/PAPERS.md)） — GDN、StreamingLLM/NSA、MLA/MLAfication/QuantMLA、DFly2/RSD(`RRSw2`)/MagicDec/Graft、および次期研究トラック（`TALA`, `Looped-Qwen3.8-27B`, `LoopRes`, `U-MoLT`, `Floodgates`, `CDB`, `RoLaQ`, `Opal`）と実装コンポーネントの対応表。
- **エンジン・OSS クレジット**: [`CREDITS.md`](CREDITS.md) — Strata, ninfer-volta, Basalt, Tencent DFly2 & AngelSpec, Hy4-Flash, vLLM, SGLang, llama.cpp, flash-linear-attention, DeepSeek-V2/V3, MLAfication, QuantMLA, X-EcoMLA, RSD, DSpark 等の謝辞一覧。
- **フォローアップ Issue**: [kuraneko1/IKISUGI#1](https://github.com/kuraneko1/IKISUGI/issues/1)（`sm_70` カーネル高速化、`k_rope Q4_0` + `inv_rms FP16`、YaRN `>256K` 接続、Looped × MLA 評価ゲート）。

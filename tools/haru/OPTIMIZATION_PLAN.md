# Haru-122B-A10B NVFP4 全面最適化 実装手順書 (Z170 Pc: 2×V100 32GB + i7-6700K 64GB RAM)

ベースコミット: `ba8dccdea` (`feat/haru-122b-gguf`)
対象環境: Tesla V100-PCIE-32GB + Tesla PG500-216 (SM70, PHB P2P 有効) / Core i7-6700K (4C8T, AVX2) / DDR4 64GB / SATA SSD (`/mnt/data1`)

## 現状ベースラインと目標

| 指標 | 現状 (`ba8dccdea`) | 最適化目標 |
|---|---:|---:|
| エキスパート配置 (GPU1 main / GPU0 peer / Host CPU) | 15 / 13 / **20 層** | **16 / 19〜20 / 12〜13 層** |
| 1フレーム計算時間 (133.3 ms 音声枠) | **76.2 ms** | **~35〜45 ms** |
| クライアント遅延 (WebSocket `local`) | **p50 184–247 ms / max 503 ms** | **p50 < 120 ms / max < 200 ms** |
| 起動ロード時間 (`place_experts_split` / 全体) | **220 s / 273 s** | **~135 s / ~165 s** (SATA コールド) |
| 会話開始 Prefill (593 pos / 180s 音声) | **12 s / 30 s** | **~3–5 s / ~8–13 s** |

---

## Phase 1: C++/CUDA エンジン最適化 (`engine/src/qwen35/`, `engine/include/strata/qwen35/`)

### 1.1 Zero-Copy P2P C ABI (`haru_llama_forward_cuda`)
- **対象**: `engine/include/strata/qwen35/engine.hpp`, `engine/src/qwen35/haru_bridge.cpp`, `engine/src/qwen35/q36_engine.cu`
- **現状の無駄**: 毎フレーム `GPU0 → CPU → pinned → GPU1 → 計算 → GPU1 → pinned → CPU → GPU0` で 4 回 DMA・3 回 memcpy・2 回 CPU 同期が発生。
- **実装内容**:
  - `haru_llama_forward_cuda(handle, x_dev, x_device, dtype_code, n, start, out_dev, out_device, torch_stream)` を追加エクスポート（既存の `haru_llama_forward` はフォールバック用に維持）。
  - `HaruBridgeSession` に再利用可能な `cudaEvent_t ev_in`（`x_device` 側）と `ev_out`（`s->device` 側）を保持。
  - 入口: `cudaEventRecord(ev_in, torch_stream)` → `cudaStreamWaitEvent(E.st, ev_in)` → `cudaMemcpyPeerAsync` で直接 P2P 転送（`dtype_code`: `0=fp32`, `1=fp16`, `2=bf16`、FP16/BF16 の場合は GPU1 側の軽量変換カーネルで `E.x` FP32 へ展開）。
  - 出口: `E.hmain` を `cudaMemcpyPeerAsync` で `out_dev` へ直接返送（必要なら GPU1 側で FP16/BF16 変換後に返送）→ `cudaEventRecord(ev_out, E.st)` → `cudaStreamWaitEvent(torch_stream, ev_out)`。

### 1.2 V100 (`sm_70`) 向け BF16 密行列のロード時 FP16 変換＋`k_gemv_f16` ベクトル化
- **対象**: `engine/src/qwen35/q36_engine.cu` (`mat()`, `k_gemv_f16`), `engine/src/prefill/gemm.cu`
- **現状の無駄**: V100 には BF16 命令・Tensor Core が無く、8.51 GiB の BF16 密行列を毎回 `native_bf16.cu`（32-bit load + shared memory リダクション）でソフト展開。Prefill 時も毎回 `bf16_to_f16_kernel` で変換している。
- **実装内容**:
  - `STRATA_Q36_BF16_TO_F16`（SM70 ではデフォルト有効、環境変数 `=0` で無効化可）を追加。
  - `mat()` のロード時に BF16 テンソルの全要素を走査し、`max_abs <= 65504.0f && all finite` を確認できたテンソルのみ FP16 (`w.type = 1`) へ変換して VRAM へ配置（VRAM 増ゼロ、超過時は安全に BF16 維持してログ出力）。
  - `k_gemv_f16` に `n_in % 256 == 0` 向けの `uint4` (`LDG.E.128`, 8 halfs/load) + `float4` ×2 + 2アキュムレータ版 `k_gemv_f16_v4` を追加。

### 1.3 Peer GPU 13 層最適化 (`Engine::experts_grouped`)
- **対象**: `engine/src/qwen35/q36_engine.cu` (`init_peer`, `experts_grouped`, `moe_end`)
- **現状の無駄**: 1 層につき 6 回の個別 `cudaMemcpyPeerAsync`（13 層で 78 回）、`T=1` でも不要な `group_entries`、未合算 8 Expert 分の 96 KB 返送（Prefill `T=512` では 50.3 MB/層）、Shared Expert との直列化。
- **実装内容**:
  - `T == 1` 専用 `PeerInPacket { uint8_t xq[3456]; int32_t ids[8]; float ewts[8]; }`（3,520 B）で **1 回の `cudaMemcpyPeerAsync`** に統合。`n_groups=8`, `grp_start={0..8}`, `ent_dst={0..7}`, `ent_tok={0}` は `init_peer()` で 1 回だけ定数初期化。
  - Peer GPU 側に `k_peer_fill_ptrs`（`ids[0..7]` から `p_grp_ptr` を生成）と `k_peer_combine_f32`（top-k 重み付き加算）を追加し、返送サイズを **96 KB → 12 KB（1/8）** に削減（Prefill `T > 1` でも Peer 側で重み付き combine して 50.3 MB → 6.29 MB へ 1/8 化）。
  - `experts_peer_kick()` / `experts_peer_wait()` に分割し、GPU1 の Expert 計算中に GPU0 の Shared Expert を並列実行（完全オーバーラップ）。

### 1.4 Host CPU 20 層最適化 (`moe_hybrid_gpu` / `moe_hybrid_cpu`)
- **対象**: `engine/src/qwen35/q36_engine.cu`, `engine/src/kernels/cpu/pool.cpp`
- **現状の無駄**: `while(cudaEventQuery)` の 1 コア 100% ビジーウェイト、毎層 `std::map` / `std::vector` 動的確保、`L.n_slots == 0` での空 `native_expert_grouped` / `group_entries` / `q8_1` 量子化、`d_miss` 転送＋96 KB H2D＋`k_merge_cpu`。
- **実装内容**:
  - `L.n_slots == 0`（Host 固定層）の専用高速パスを実装：
    - GPU 側の `group_entries`・空 `native_expert_grouped`・`xq` 量子化をすべてスキップ。
    - `h` / `ids` / `ewts` を単一 pinned パケット（`T=1` で 12.35 KB）で D2H。
    - ビジーウェイトを `cudaEventSynchronize(ev_route)`（`cudaDeviceScheduleYield` または `_mm_pause` + `sched_yield` フォールバック）に置換。
    - `std::map` / `std::vector` / `row_ids` / `H.score` 更新を全撤去し、事前確保配列で `jobs` を構築。
    - CPU 側（AVX2 FMA）で `ewts` 重み付き combine を完結させ、**12 KB のみ H2D**（`d_miss`・`k_merge_cpu` 廃止）。
  - Shared Expert を `ev_route` 記録直後に `st` へ投入し、CPU 計算と完全オーバーラップ。
  - Prefill (`T > 1`) の `moe_hybrid_cpu` でも Expert ID 順の 2-pass カウント＋スキャッタ（`std::map` 廃止）と CPU 側 combine（H2D 1/8）を適用。

### 1.5 全 48 層向け部分 CUDA Graph (`SplitGraphs`)
- **対象**: `engine/src/qwen35/q36_engine.cu` (`GSet`, `forward_from_x`, `place_experts_split`, `reset_graphs`)
- **現状の無駄**: `place_experts_split()` が `E.use_graph = false` にしてしまい、1 フレームあたり ~750 回の eager カーネル launch が発生。
- **実装内容**:
  - `GSet::SplitGraphs` を追加し、`T == 1` デコード時に全 48 層を以下でキャプチャ・リプレイ：
    1. `main_blk`: 初期 `k_rms` 〜 GPU0 連続層（Layer `0..n_gpu0-1`）を一括 1 グラフ化。
    2. Peer 各層: `peer_pre[li]`（前層 `moe_end` 融合 + Mixer + Router + `PeerInPacket` パック）、`peer_sh[li]`（Shared Expert）、`peer_exec[li]`（`dev_peer`/`pst` 上の `k_peer_fill_ptrs` + `native_expert_grouped` + `k_peer_combine_f32`）。
    3. Host 各層: `host_pre[li]`（前層 `moe_end` 融合 + Mixer + Router + D2H パック）、`host_sh[li]`（Shared Expert）。
    4. `final_moe_end`: 最終層の `moe_end` → `hmain`。
  - 既存単一 GPU 経路（`E.use_graph`）は不変のまま維持し、`E.use_split_graph` で独立制御（`STRATA_SPLIT_GRAPH=0` で無効化可）。

### 1.6 起動ロード並列化 (`place_experts_split`) + VRAM 予算最適化
- **対象**: `engine/src/qwen35/q36_engine.cu` (`place_experts_split`, `haru_session_open`)
- **実装内容**:
  - Resident 層の `cudaMemset`（38 GB ゼロクリア）と Host 層の `std::memset`（27 GB ゼロクリア）を廃止（末尾パディングと `kMmqTail` のみゼロ初期化）。
  - ダブルバッファ Pinned Staging（32 Expert ≒ 162 MiB × 2 面）＋ 4 スレッド並列パッキング＋`cudaMemcpyAsync` で 7,168 回同期コピー → 224 回非同期 DMA に集約。
  - 層完了ごとに `madvise(..., MADV_DONTNEED)` を発行し、64 GB RAM のページキャッシュ圧迫と `cudaHostAlloc` 競合を防止。
  - `STRATA_HARU_RESERVE_GIB` デフォルト見直し（`1.0 → 0.5 GiB` で GPU1 に +1 層）、`STRATA_HARU_TORCH_RESERVE_GIB` は Phase 2 のチャンク化・`embed_tokens` CPU 化後に `14.5 → 7.0 GiB` 前後へ削減して GPU0 に +6 層追加配置。

---

## Phase 2: Haru Python/PyTorch ランタイム最適化 (`/home/ryu/haru-work/Haru`)

### 2.1 `VibeVoiceCodec.encode` 8 秒チャンク化（180s ピーク 5.7 GiB → 0.25 GiB）
- **対象**: `haru/haru/models/vibevoice_codec.py`
- **実装内容**: 完全因果 `Encoder` の `state` を引き継ぎながら 8 秒（60 フレーム = 192,000 サンプル）単位でチャンク処理。出力は非チャンクと数学的に完全一致しつつ、一時ピーク VRAM を **-5.45 GiB** 削減。

### 2.2 V100 向け FP16 化・定数キャッシュ・`lm.embed_tokens` CPU 配置
- **対象**: `haru_llama/haru_llama/model.py`, `haru/haru/models/haru.py`, `haru/haru/models/meanflow_head.py`, `haru/haru/session.py`
- **実装内容**:
  - SM70（`major < 8`）では Codec・MeanFlowHead・AudioProjector・`lm_head` を `torch.float16` へ変換し V100 FP16 Tensor Core を解放。
  - `lm.embed_tokens`（1.421 GiB）を CPU 配置（1 トークン 6 KiB の H2D のみ、遅延増 < 0.02 ms）。
  - `MeanFlowHead` の定数 `t_embed(0) + dt_embed(7.0) + h_embed(1.0) + omega_embed(w)` を事前キャッシュ。
  - `haru.py` の `output_embedding[stream_ids].float()` 事前キャッシュ、`sampling.py` の `_banned` 事前 GPU Tensor 化。

### 2.3 Codec・MeanFlow・`lm_head` の CUDA Graph 化 + `haru_llama_forward_cuda` 接続
- **対象**: `haru/haru/models/vibevoice_codec.py`, `haru/haru/models/meanflow_head.py`, `haru/haru/models/haru.py`, `haru_llama/haru_llama/engine.py`
- **実装内容**:
  - `CodecStream.encode` / `CodecStream.decode` を double-buffered static state で CUDA Graph 化。
  - `MeanFlowHead.sample`（1-step）と `lm_head` を CUDA Graph 化。
  - `Sequence.forward` (`haru_llama/engine.py`) で `haru_llama_forward_cuda` が存在する場合は PyTorch CUDA Tensor の `data_ptr()` と `torch.cuda.current_stream().cuda_stream` を直接渡して P2P 1 発化。
  - `session.py` の出力 D2H（`token` + `audio`）を pinned buffer 経由の非同期コピー＋単一同期に集約。

### 2.4 WebSocket 低遅延化・CPU スレッド競合解消
- **対象**: `haru/haru/server.py`, `client/src/audio-processor.ts`, `~/haru-work/run_server.sh`
- **実装内容**:
  - `run_server.sh`: `STRATA_HARU_THREADS=3`（4 物理コア中 1 コアを asyncio / PyTorch / OS 用に常時確保）、`STRATA_HARU_RESERVE_GIB=0.5`、`STRATA_HARU_TORCH_RESERVE_GIB=7.0`（実測 `codec_peak.py` に合わせて調整）。
  - `haru/server.py`: WebSocket 受信タスクと推論・送信タスクを `asyncio.Queue` で分離し、推論中のマイクパケット滞留を解消。`local` プロファイルの `playout_start_ms` / `catchup_target_ms` を低遅延化。

---

## Phase 3: ビルド・検証・実機入れ替え手順

1. **エンジンビルド & 単体検証** (`~/Strata-haru`):
   - `cmake --build engine/build-haru --target strata_haru haru_bridge_test -j4`
   - `./engine/build-haru/haru_bridge_test` 通過確認
   - `cuda_spill_guard` 通過確認（レジスタスピル未増加）
2. **数値一致 & ピーク VRAM 実測**:
   - `tools/haru/codec_peak.py` で 180 秒音声チャンク化後のピーク VRAM を実測し、`STRATA_HARU_TORCH_RESERVE_GIB` の安全下限を確定。
   - `tools/haru/lm_prefill_check.py` で BF16 ベースラインとの cosine 類似度（≥ 0.999）および次トークン一致率（≥ 99%）を検証。
3. **実機サーバー入れ替え & E2E ベンチマーク**:
   - 稼働中 `haru-llama-server` を再起動して新 `libstrata_haru.so` + 新 Haru ランタイムを適用。
   - `tools/haru/haru_e2e.py` で実会話完走を確認し、起動時間・prefill 時間・デコード ms/frame・WebSocket レイテンシ（p50/max）を記録。
4. **GitHub 反映**:
   - 検証通過した C++/CUDA 変更を `kuraneko1/IKISUGI` の `feat/haru-122b-gguf` ブランチへ push（`main` にはマージしない）。

---

## Phase 4: 次期ステップ（役割分担と追加高速化ロードマップ）

### Python / C++ 役割分担の方針
- **Python 側に残す（制御層・低コスト・高保守性）**:
  - `aiohttp` WebSocket サーバー・セッション管理・プロンプト構築・トークナイザ・DRY・`sphn`（実体は Rust ネイティブ）・CPU `lm.embed_tokens`（6 KiB/frame）。
- **C++/CUDA / Triton 側へ寄せる（重い GPU 演算のみ）**:
  1. **プロンプト KV+GDN 状態スナップショットキャッシュ（C ABI）**: 同じキャラ＋参照音声の 2 回目以降の会話開始を **23〜25 s → 0.2 s 以下** へ短縮（ホスト RAM 上に LRU 4 件保持、追加 VRAM 0）。
  2. **Host 13 層向けサブ層 GPU ストリーミング Prefill（`STRATA_HARU_STREAM_PF`）**: 64 Expert × 2 面（`0.63 GiB`）のダブルバッファで Host 固定層を Prefill 時のみ GPU ストリーミング実行し、初回 180 秒音声 Prefill を **23〜25 s → 約 8〜12 s** へ短縮。
  3. **`lm_head` の Strata C++/CUDA Q8_0 GEMV 化**: `248,320 × 3,072`（1.42 GiB FP16）を C++/CUDA の 1 カーネル Q8_0 GEMV に移し、**VRAM 半減（-0.71 GiB → GPU1 へ +1 層追加可能）と高速化**を同時に達成（`PAD`/`EOP` 行は FP32 保護）。
  4. **`VibeVoiceCodec` の V100（`tl.float16`）Triton / CUDA 化**: `haru/codec_triton` を `tl.float16` 対応にして、V100 上でのエンコード・デコードを **~4〜6 ms → ~1 ms 未満** へ短縮。
  5. **余剰 VRAM のホット Expert スロットキャッシュ**: GPU1 の空き VRAM に Host 13 層の頻出 Expert をキャッシュし、デコード時間を **~51 ms → ~35〜40 ms/frame** へ短縮（完全非破壊）。

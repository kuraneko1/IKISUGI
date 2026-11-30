# GigaChat4-37B-A4B (`strata-gigachat4`) 最適化ロードマップ：無劣化路線 vs トレードオフあり路線

対象環境: **Z170 Pc** (`Tesla V100-PCIE-32GB`, `sm_70`, CUDA 12.9, 100% GPU)
対象モデル: `GigaChat4-37B-A4B-Q4_K_M.gguf` (`24 GDN + 8 MLA-DSA` 層, 192 routed + 1 shared MoE)

---

## 計測サマリー（再現可能テレメトリー：`--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp`, temp=0）

| Phase | Commit | Prefill 10K (ms / tok/s) | Prefill Launches | Decode B=1 (tok/s / ms/tok) | Decode Launches/tok | 主な内容 |
|:---|:---|---:|---:|---:|---:|:---|
| Baseline (P32) | `bd32478d8` | 2,529.4 ms (4,048.4) | 10,777 | 118.79 (8.076) | 1,041.0 | HMMA.884 MoE, PLD+MTP-4, Verify B=2..8 |
| Phase 33 | `7895ffbb3` | 2,527.7 ms (4,051.1) | 10,777 | 123.44 (7.516) | 1,041.0 | MLA Split-K 8-head `int4` SMEM, 並列 `radix_pick_bin` |
| Phase 34+35 | `503fa5401` | 2,469.1 ms (4,147.2) | 10,777 | 127.15 (7.303) | 984.0 | Decode 9-Exp `uint4` MoE, Fused `gated_norm→Q8_1`, Q6_K HMMA, Flash-MLA `char4` |
| Phase 36 | `72cdcaac2` | 2,468.8 ms (4,147.8) | 10,777 | 129.80 (7.142) | 984.0 | `ldg_u2_align2` + 4-row/CTA `moe_down_combine` |
| Phase 37 | `58f490e1a` | 2,386.6 ms (4,290.6) | 10,825 | 129.71 (7.149) | 984.0 | **Chunkwise WY GDN (`C=64`, Volta `HMMA.884`)**（64K Prefill `-927 ms`） |
| **Phase 38** | *(HEAD)* | **2,397.3 ms (4,271.5)** | **10,825** | **132.10 (7.170 GPU / 7.57 wall)** | **904.0 (-80/tok)** | **Full-1M $O(1)$ 4-gram PLD + Single-CTA Exact Top-K (GVR着想) + Opt-In Skip Softmax** |

---

## 路線 A：完全無劣化（Lossless / Bit-Exact）トラック【デフォルト動作】

数学的・ビットレベルで出力品質を一切落とさない最適化群。

### 実装済み（Phase 32〜38）
1. **FP16 KV Cache（デフォルト）**: `--kv-q8` 未指定時は完全FP16精度。
2. **Chunkwise Parallel WY-Representation GDN (`C=64`, Phase 37)**:
   - `engine/src/gigachat4/gigachat4_gdn_chunk.cuh`（`k_gdn_chunk64_wy_prep` + `k_gdn_chunk64_state_recur`）
   - 2段階並列ブロック三角逆行列 (`16→32→64`) + Volta `HMMA.884` + FP32レジスタ常駐状態 `S[64,128]`。
   - 死領域 `pf_qkv` 再利用により **VRAM増 0 B**。10KでGDN `244.7 → 159.6 ms`、64Kで `1,780.3 → 1,236.8 ms`（Prefill全体 `-927.2 ms`）。
   - オプトアウト: `STRATA_NO_CHUNK_GDN=1`
3. **Full-1M $O(1)$ 4-gram Rolling-Hash `PromptSuffixDrafter` (Phase 38a)**:
   - `HT_BITS=20`（1Mスロット, Host RAM 8 MB, VRAM 0 B）のインクリメンタル4-gramハッシュ索引で、1,048,576トークン全履歴から `< 1 μs` でサフィックスドラフト候補を探索。
   - Speculative Verification で完全検証されるため出力は100%無劣化。
4. **Single-CTA 512-thread 2048-bin SMEM Exact Top-K (`k_gvr_exact_topk_single_cta`, Phase 38b)**:
   - NVIDIA TensorRT-LLM GVR (`arXiv:2604.22312`) に着想を得た3パス（11+11+10 bit）単一CTA SMEM基数選択。
   - 1 MLA層あたり 11 launch → **1 launch** へ削減し、Decode全体で **`-80` launches/tok (`984 → 904/tok`)**。
   - CUDA Graph実行で **`129.80 → 132.10 tok/s` (+2.3 tok/s)**。`> 131,072` トークン時は既存の多CTA Radixへ自動フォールバック。
   - `STRATA_NO_GVR=1` との一致検証済み、`compute-sanitizer --tool memcheck` **0 errors**。

### 今後の無劣化候補
- **Fused Norm + Residual / Epilogue 統合**: 現在 Decode で `k_rmsnorm_gate_up_f32` (145回/tok, `0.585 ms/tok`) と `k_gated_norm_down_apply_vec4_f32` (145回/tok, `0.417 ms/tok`) が計290回起動・`1.00 ms/tok` を消費。前段GEMV/MoEのエピローグ融合で大幅なlaunch削減が可能。
- **GVR V2 Self-Sampling Exact Top-K (`>131K` 向け)**: 超長文（256K〜1M）でも単一〜2パスでBit-Exact Top-Kを維持。
- **Multi-layer Indexer (MLI, `arXiv:2611.03768`) CUDA Stream パイプライン**: 学習不要・無劣化のまま、次MLA層のIndexerを前層のAttention/MoEとストリーム並列化。

---

## 路線 B：トレードオフあり（Opt-In 近似・量子化・計算削減）トラック【デフォルト OFF】

速度・VRAM効率をさらに引き上げるためのオプトイン機能群。必ず明示フラグ・環境変数で有効化する。

### 実装済み
1. **`--kv-q8`（Q8_0 MLA KV Cache 量子化）**:
   - **効果**: KV Cache VRAM を約50%削減し、**Tesla V100 32GB 単体で 1M context (1,048,576 tok)** を稼働可能に。
   - **トレードオフ**: ブロックサイズ32の対称8-bit量子化誤差（短文16-tokテストではFP16と100%一致）。
2. **`STRATA_SKIP_SOFTMAX=<float>`（Phase 38c, BLASST Skip Softmax, デフォルト `0.0f` = OFF）**:
   - **概要**: NVIDIA TensorRT-LLM BLASST に着想を得て、`k_flash_mla_sparse_wmma_q8` 内で全32ヘッドのブロック最大スコアが `m_old - skip_thresh` 未満なら `P @ V` WMMA をスキップ。
   - **実測結果（10K `--kv-q8`）**: `TH=0` (`2,398.7 ms`) / `TH=10` (`2,397.4 ms`) / `TH=6` (`2,399.6 ms`) / `TH=4` (`2,398.8 ms`) / `TH=2` (`2,398.8 ms`) — **速度差 0 ms**。
   - **技術的知見**: Dense Attention と異なり、GigaChat4 の MLA-DSA では Lightning Indexer が既に Top-2048（1M時 99.8%疎）へ厳選済みであり、さらに32ヘッド共有タイルで全ヘッド同時に閾値未満になるタイルが実質ゼロのため、BLASST の効果は出ないことが実証された。

### 今後の高レバレッジ近似候補（2026年論文ベース・オプトイン設計）
1. **IndexCache / IndexShare (`STRATA_INDEX_SHARE=1`, `arXiv:2603.12201`)**:
   - 8つの MLA 層を Full(F) / Shared(S) に分割（例: 4F+4S または 2F+6S）し、S層は直前F層の Top-2048 インデックスを再利用。学習不要。
   - **期待効果**: 長文（64K〜1M）の Indexer 計算（`k_flash_indexer_wmma_f16` + Top-K）を **50〜75% 削減**（論文実績: Prefill 最大1.82×、Decode 最大1.48×）。
   - **トレードオフ**: S層でのわずかなAttentionリコール低下（特に Needle-in-a-Haystack 系で要評価）。
2. **LatentIndex + Hierarchical Selection (`arXiv:2610.04635`)**:
   - 共有Latent表現＋層固有の軽量再スコアリングにより、IndexCache比でリコール +3.28pt 改善しつつ Decode Indexer を 2.3〜2.7× 高速化。
3. **Dynamic Sparse Top-K (`STRATA_DSA_TOPK=1024`, デフォルト `2048`)**:
   - Prefill最大ホットスポット `k_flash_mla_sparse_wmma_q8`（`455.6 ms`, 19.2%）と Decode `k_mla_sparse_attn_splitk_4h_q8`（`0.580 ms/tok`, 8.1%）の計算・帯域を直接 **50% 削減**。
   - **トレードオフ**: 超長文での長距離依存リコール低下（要約・会話向けオプトイン）。

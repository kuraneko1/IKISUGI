# GigaChat4-37B-A4B (`strata-gigachat4`) 無劣化最適化 操作記録・エンジニアリング指標

- **対象環境**: Z170 Pc / `Tesla V100-PCIE-32GB` (`sm_70`, 80 SMs, 96 KB SMEM/SM, 6 MB L2, HBM2 ~750 GB/s, FP16 TC 持続 ~80 TFLOPS, CUDA 12.9)
- **対象モデル**: `GigaChat4-37B-A4B-Q4_K_M.gguf` (`22,175.86 MiB`, 32層 = 24 GDN + 8 MLA+DSA, 192 Experts / Top-8 + 1 Shared, MTP 1層)
- **制約**: **100% GPU（CPUフォールバックゼロ）・100%無劣化（量子化・近似なし）**

---

## 1. 全体推移サマリ（Phase 3 ベースライン → Phase 22 最新）

| 指標 | Phase 3 基準 | Phase 11 (Flash-Idx) | Phase 19 (Decode大改修) | **Phase 22 (Prefill大改修)** | 累計倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **10K 単体 Prefill** | 31.2 tok/s (328.5 s) | 3,265.5 tok/s (3.14 s) | 3,303.5 tok/s (3.10 s) | **4,037.7 tok/s (2.54 s)** | **129.5×** |
| **0→256K スイープ総時間** | — (Phase 10: 313.1 s) | 229.85 s | 224.43 s | **173.34 s** | **1.81×** |
| **256K 区間 Prefill** | — (Phase 10: 504.6) | 759.4 tok/s | 789.6 tok/s | **1,054.5 tok/s** | **2.09×** |
| **Short Decode `B=1`** | 90.1 tok/s | 91.8 tok/s (Ph12) | 131.1 tok/s | **131.1 tok/s** | **1.46×** |
| **Short Decode `MTP-3`** | — | 122.3 tok/s (Ph13) | 142.0 tok/s | **142.0 tok/s** | **1.58× (vs B=1基準)** |
| **10K Decode `B=1`** | 26.4 tok/s | 76.2 tok/s (Ph12) | 111.8 tok/s | **111.8 tok/s** | **4.24×** |
| **256K Decode `B=1`** | — | 64.7 tok/s | 95.8 tok/s | **95.9 tok/s** | **1.48× (vs Ph11)** |

---

## 2. 最適化フェーズ別 操作記録（どこを見て → 何を直し → どう改善したか）

### Prefill 最適化（Phase 6–11, 20–22）

| Phase | 観測したボトルネック（指標・根拠） | 実施した無劣化最適化 | 改善結果（実測） |
| --- | --- | --- | --- |
| **Ph 6** | 1トークン逐次Prefill (`31 tok/s`)、GDN起動過多・CPU MoEグルーピング | 4起動バッチGDN (`k_gdn_step_multi_f32`)、100% GPU MoEグルーピング、Grouped FP16 TC MoE (`PF_CHUNK=256`)、`--profile-prefill` 導入 | 10K Prefill: `31.2 → 436.9 tok/s` |
| **Ph 7** | `pf_mla_attn` が `11.18 s`（スカラ32倍冗長KV読み込み） | FP16 TC `cublasGemmStridedBatchedEx` + `int4` 疎KVギャザー + GPUバッチRadix Top-2048 + `PF_CHUNK=1024` | 10K Prefill: `436.9 → 2,110.2 tok/s` (4.85 s) |
| **Ph 8** | Radix 5-pass 遅延、`gather_kv` 遊休スレッド、2-pass Softmax | 3-Pass 2048-bin 並列Radix (`Radix2KState`)、0%遊休4行 `gather_kv_fast`、1-pass Softmax、`PF_CHUNK=2048, PF_SUB_T=64` | 10K Prefill: `2,110 → 2,501.0 tok/s` (4.09 s) |
| **Ph 9–10** | GDN再帰 `610 ms`、MoE L2キャッシュ溢れ、逐次Embed | 並列Conv1D、Pre-Exp + ゼロ同期2列GDN (`610→305 ms`)、**L2常駐1エキスパートTC MoE** (`3.93 MB < 6 MB L2`)、1起動バッチEmbed、`PF_CHUNK=5120` | 10K Prefill: `2,501 → 3,152.2 tok/s` (3.25 s) |
| **Ph 11** | 256Kで `pf_idx_dots` (256 MB) が毎トークン536 MB HBM往復 | `#include <mma.h>` 融合 **Flash-Indexer WMMA** (`k_flash_indexer_wmma_f16`: `Q@K^T` + ReLU + 64ヘッド重み和 + 因果マスクをSMEM融合、`BT=4` K再利用) | 10K: `3,265.5 tok/s` / 256K総時間: `313.1 → 229.9 s` (`505→759 tok/s`) |
| **Ph 18–19** | `PF_IDX_SCORES_CAP` 不足で長文 `sub_T` 縮小、GDN状態アクセス非コアレス | `PF_IDX_SCORES_CAP=17M` (`sub_T=64` を256Kまで維持)、128-bit `float4` 4列GDN (`k_gdn_step_multi_4col_f32`)、`BT=8` Flash-Indexer | 10K: `3,303.5 tok/s` / 256K: `224.4 s` (`789.6 tok/s`) |
| **Ph 20** | `pf_mla_attn` が10Kで `791.3 ms` (26%)・64Kで `5,939 ms` (`pf_kv_gather` 150 MBのHBM3往復 = 10Kで558 GB) | **1起動融合 Flash-MLA-Sparse WMMA** (`k_flash_mla_sparse_wmma_f16`: 87 KB動的SMEM、`sm_70` WMMA正確行マップによるレジスタ常駐 `O`＋Online Softmax＋ワープ単位ゼロ除算 `int4` ギャザー)、`PF_SUB_T=160`（80 SM × 2波）、`pf_kv_gather` 150 MB解放 | `pf_mla_attn`: 10K `791 → 410.5 ms` (**1.93×**)、64K `5,939 → 3,285 ms` (**1.81×**) |
| **Ph 21** | `pf_moe_routed_tc` が10Kで `926.6 ms` (33%)（35,712回の `cublasGemmEx` 起動・`x_e` 2重読込） | エキスパート `gate+up` 連結デクォント＋**単一 `N=1536` `cublasGemmEx`**＋`k_swiglu_interleaved_clamp_to_f16` | `pf_moe_routed_tc`: 10K `926.6 → 799.8 ms`、64K `5,248 → 4,442 ms` |
| **Ph 22** | 64K `pf_mla_indexer` が `7,692 ms`（41.9 TFLOPS止まり：`1×4` タイルでLDS律速＋`sh_c` 書き戻し＋1ブロック/SM） | **2×4 レジスタタイリング Flash-Indexer WMMA**（`sm_70` `xor 1/4/16` シャッフルで `sh_c` 撤廃、`d_head=128` 2分割ストリーミングでSMEM `45.3 KB < 48 KB` → **2ブロック/SM**、`b_frag` 再利用で 6 LDS / 8 MMA、`BT=16`） | `pf_mla_indexer`: 64K `8,666 → 6,141 ms` (**1.41×**) / **10K: `4,037.7 tok/s`** (**103.8% 理想比**) / **256K: `173.3 s` (`1,054.5 tok/s`, +33.6%)** |

### Decode 最適化（Phase 12–19）

| Phase | 観測したボトルネック（指標・根拠） | 実施した無劣化最適化 | 改善結果（実測） |
| --- | --- | --- | --- |
| **Ph 12** | 1トークンあたり数百回のCPUカーネル起動オーバーヘッド | デバイスポインタ `forward_token_dpos` + **CUDA Graph Decode** (`forward_token_graphed`, 4096バケット `seq_cap`, 1 `cudaGraphLaunch`) | Short `B=1`: `91.8 tok/s` / 10K `B=1`: `76.2 tok/s` |
| **Ph 13** | `B=1` Decode のメモリ帯域律速を打破するため投機実行導入 | **MTP Batch Speculative Verification** (`--mtp-spec K`, 1重み読込マルチベクトル `__dp4a` GEMV `k_gemv_*_vec_f32<B>`, GDN状態スナップショット/ロールバック, CUDA Graph Verify) | Short `MTP-3`: `122.3 tok/s` (97.4% acc, 256/256完全一致) |
| **Ph 14–16** | `gated_norm` `2.57 ms`, `mla_sparse_attn` `1.82 ms`, `moe_router` `0.82 ms`, `gdn_conv_l2` `0.41 ms` | 2起動 `float4` コアレス `gated_norm` (`1.31 ms`)、**4ヘッドレジスタ常駐 Shared-KV Split-K MLA** (`0.94 ms`)、192ブロック `float4` Router＋1ワープTop-8 (`0.52 ms`)、直接参照GDN (`repeat_interleave` 撤廃)＋融合 `k_gdn_rmsnorm_gate_f32` | 10K `B=1`: `76.2 → 100.0 tok/s` / Short `MTP-3`: `128.5 tok/s` |
| **Ph 17** | `moe_shared` (`0.90 ms`) が `moe_routed8` と別起動、`dot_q4k_q81_warp` がスカラ読込、長文Indexer/Radix遅い | **9エキスパート融合MoE**（Routed-8 + Shared slot 8：`3.41 → 2.89 ms`）、`dot_q4k_q81_warp` 64-bit `uint2` 読込、128鍵 Flash-Indexer + 3-pass 2K Radix Decode | Short `B=1`: `121.7 tok/s` / 10K `B=1`: `104.3 tok/s` |
| **Ph 19** | `gdn_recurr` が `0.714 ms`（`96 MB` なのに 134 GB/s = **18%帯域** → 原因：`state[row, head, col]` でワープ内ストライド 16 KB 非コアレス！） | **GDN状態レイアウト転置 `[h_v, 128_col, 128_row]` + 128-bit `float4` 4列再利用** (`0.714 → 0.201 ms`, **3.55×**)、GDN α/β Q4_K 融合カーネル (`0.243 → 0.179 ms`)、>32K向け `KTILES=8` (512鍵) Flash-Indexer、Decode Radix 80 SM化、`dot_q6k_q81_warp` `uint2` 化、`moe_act`/`moe_act_q8_1` 9エキスパート領域バグ修正 | Short `B=1`: **`131.1 tok/s`** / Short `MTP-3`: **`142.0 tok/s`** / 10K `B=1`: **`111.8 tok/s`** / 256K `B=1`: **`95.9 tok/s`** (+48.0%) |

---

## 3. 自己改善のための診断チェックリスト（今後の最適化プロトコル）

1. **実測帯域・実測TFLOPSを必ず理論値と割る**
   - 例：`gdn_recurr` `96 MB / 0.714 ms = 134 GB/s`（V100 750 GB/sの18%）→ 即座に「非コアレスアクセス」と断定でき、レイアウト転置で **3.55倍** 改善。
   - 例：`pf_mla_attn` `558 GB / 750 GB/s = 744 ms` vs 実測 `791 ms` → 「`pf_kv_gather` のHBM往復が支配的」と断定でき、Flash-MLA-Sparse融合で **1.93倍** 改善。
   - 例：`pf_mla_indexer` `281.5 TFLOPs / 6.72 s = 41.9 TFLOPS` → 「`1×4` タイルによるLDS律速＋1ブロック/SM」と断定でき、`2×4` タイリング＋2分割SMEMで **1.41倍** 改善。
2. **SM占有率・波数（Wave Quantization）を見る**
   - V100は **80 SMs / 96 KB SMEM**。`64` ブロック起動は20%遊休、`160` ブロックはちょうど2波（100%稼働）。SMEM `> 48 KB` は1ブロック/SM、`<= 48 KB` は2ブロック/SM。
3. **カーネル起動失敗・メモリ破壊を即検知する**
   - `__launch_bounds__(128, 2)` のまま256スレッド起動するとCUDAは静かに起動失敗する → 物理限界を超える異常な高速化が出たら即座にエラーと出力トークンを疑う。
   - 謎のNaNや重み破損は `compute-sanitizer --tool memcheck` で1発特定できる（Ph18の `moe_act_q8_1` 864B OOBを1回で特定）。

---

## 4. 確認済みデッドエンド（再試行禁止）

- **8エキスパート一括 `dequant_f16` (31.4 MB)**: V100の6 MB L2を溢れさせ `1,170 → 3,057 ms` に悪化。1エキスパート（3.93 MB）L2常駐が最適。
- **`k_moe_q4k_gate_up_swiglu_q81_9exp` (216ブロック融合量子化)**: 1728ブロック→216ブロックでレイテンシ隠蔽が低下し `2.89 → 2.98 ms` に悪化。
- **16ブロック自己同期 1起動 `gated_rmsnorm`**: 16 SMのみの `gate_down` 読込＋スピン待機が80 SMの2起動版より遅い (`1.28 → 1.39 ms`)。
- **`ATT_B=2` ミニバッチMLA**: V100のSMを飢餓させ `3,522 → 4,743 ms` に悪化。
- **`k_mla_sparse_attn_splitk_8h_smem_f16`**: 共有メモリQのオーバーヘッドで4ヘッドレジスタ常駐版より遅い (`0.94 → 1.78 ms`)。
- **`gated_rmsnorm_batch` (`T=5120`) の非GEMM化**: `T=5120` では `cublasSgemm` のL2タイリングが `k_gated_norm_down_apply_vec4_batch_f32` より100 ms速い。


---

## 5. Phase 23–26 追記（Decode 実用無劣化目標 99.7% 達成・256K `B=1` 100 tok/s突破）

| Phase | 観測したボトルネック（指標・根拠） | 実施した無劣化最適化 | 改善結果（実測） |
| --- | --- | --- | --- |
| **Ph 23** | `MTP-3` Verify (`B=4`) が `24.1 ms/step`（`B=1` の 3.15倍）：MoEが4トークン×8エキスパート=32回独立読込＋別起動Shared Expert | **トークン間エキスパート重複排除 + Shared Expert融合** (`k_moe_dedup_build_b4`, `k_moe_q4k_gate_up_swiglu_dedup_b4`, `k_moe_down_dedup_scatter_b4`, 100% CUDA Graph安全) | Short `MTP-3`: `142.0 → 150.0 tok/s` (256/256一致) |
| **Ph 24a** | `MTP-3` プロファイルで `gdn_recurr` が **`5.78 ms/step` (26.6%)**（`ssm_snap` 72回 D2D memcpy 144 MB + 528グラフノード！） | **1起動レジスタ常駐 `k_gdn_step_b4_snap_f32<B>` + `k_ssm_conv1d_silu_b4_snap_f32<B>`**（状態読込1回、レジスタから直接スナップショット書出、D2D memcpy完全撤廃） | `gdn_recurr`: **`5.78 → 0.66 ms/step` (8.8×)** / `MTP-3`: `150.0 → 156.4 tok/s` |
| **Ph 24b** | `dedup_b4` と `k_gemv_q4k/q6k_q81_vec_f32` が `x_q8` をグローバルから反復読込（4ワープ） | **8ワープ (`Block=256`) + 共有メモリ `x_q8`/`act_q8` キャッシュ**（テンプレート `B` 厳密サイズでSM占有率維持） | `MTP-3`: `156.4 → 169.4 tok/s` |
| **Ph 25** | `MAX_SPEC_K=3` 上限＋非Graph `forward_mtp_step` | `MAX_SPEC_K=7` (`B<=8`) 拡張 + **CUDA Graph 化 `forward_mtp_step_graphed`** | Short `MTP-4`: `175.7 tok/s` |
| **Ph 26** | **`memcpy(&xr, xb->qs, 8)` と `memcpy(&qr, qp, 8)` が `int8_t*`/`uint8_t*`（1バイト整列）のため `nvcc` が 8本の `LDG.U8`/`LDS.U8` を生成していた！** | **真の64-bit `LDG.E.64` (`__ldg(reinterpret_cast<const uint2*>)`) + `__half2` + 32-bit `LDS.U32` (`reinterpret_cast<const int32_t*>`)** を全 `Q4_K`/`Q6_K` Decode/Verifyカーネルに適用 | **Short `MTP-4`: `175.7 → 222.4 tok/s` (`99.7%` 実用目標達成！, 256/256完全一致)** / **Short `MTP-3`: `210.9 tok/s`** / **Short `B=1`: `131.1 → 143.6 tok/s`** / **10K `B=1`: `111.8 → 120.8 tok/s`** / **10K Prefill: `4,103.1 tok/s`** |

### 教訓（Phase 26 の特大ブレイクスルー）
- CUDA において `const uint8_t*` や `int8_t[]` に対する `memcpy(&u2, ptr, 8)` は、コンパイラが1バイト整列とみなすため **8本のバイトロード命令に展開される**。ブロックサイズが16バイト整列保証の `Q4_K`（144 B）と4バイト整列保証の `Q81BlockDev::qs`（オフセット4、構造体36 B）では、明示的な `reinterpret_cast<const uint2*>` / `reinterpret_cast<const int32_t*>` を使うだけで **全Decode/Verifyが一撃で +10〜27% 高速化** する。

### Phase 26 最終確定ベンチマーク（0→256K 連続スイープ / Tesla V100 32GB / 100% GPU / 100%無劣化）
- **10K 単体 Prefill (`--bench-ctx 10240`)**: `4,103.1 tok/s` (`2.50 s`, 理想ルーフライン比 `105.5%`)
- **0→256K 連続スイープ総時間**: `170.60 s`（平均 `1,535.4 tok/s`、256K区間 `1,065.7 tok/s` = 実用目標比 `93.0%`）
- **Short Decode `MTP-4` (`--mtp-spec 4`)**: `222.4 tok/s`（実用無劣化目標比 **`99.7%`**, `256/256` 完全一致）
- **Short Decode `MTP-3` (`--mtp-spec 3`)**: `210.9 tok/s`（`verify 16.1 ms/step`）
- **Short Decode `B=1` (CUDA Graph)**: `143.6 tok/s` (`6.96 ms/tok`)
- **10K / 64K / 128K / 256K Decode `B=1`**: `120.8 / 114.3 / 109.7 / 102.4 tok/s`（256Kまで全域 100 tok/s超、10K→256K遅延増 `+1.49 ms/tok`）

### Phase 27: Inkling2 方式 確信度ゲート付き投機デコード (`Confidence-Gated Speculative MTP`)
- **参考元**: `engine/src/inkling2/inkling2_engine.cu` (`draft_confident` + `D7` Unbiased Truncated-Geometric MLE `alpha` + Consecutive-Abort Cooldown)
- **実装**:
  - 1パス Online Softmax Argmax カーネル (`k_argmax_pmax_pass1_f32` / `pass2`) により、追加HBM読込ゼロで MTP ドラフトの Top-1 確率 `pmax` を取得。
  - `k==0` で `pmax < 0.50` なら即座にドラフトを打ち切って `B=1` へフォールバック、`k>=1` で `pmax < 0.55` または累積確率 `< 0.30` なら早期打ち切りして確信度の高い先頭 `k` トークンのみ Verify。
  - 3連続アボートまたは `alpha < 0.55` で指数バックオフ・クールダウン（8→16→32トークン）に入り、空振りコストを完全遮断。
- **実測改善**:
  - **Short `MTP-4`**: `222.4 → 224.0 tok/s`（実用目標比 **100.5%**、256/256完全一致、受理率 `96.6% → 98.5%`）
  - **1K `MTP-4`**: **`221.5 tok/s`**（受理率 `100.0%`）
  - **10K `MTP-4`**: `58.5 → 117.1 tok/s`（**2.00倍**、`B=1` 120.8 の 97%を維持）
  - **32K `MTP-4`**: `49.6 → 113.5 tok/s`（**2.29倍**、`B=1` 116.5 の 97%を維持）

### Phase 28: Prefill 時 MTP 経路完全スキップ + 長コンテキスト `mla_part_out` 範囲外書込修正
- **観測した問題**:
  1. MTP 有効時の Prefill で全トークンに対し `pf_h_nextn` の `output_norm` と `forward_mtp_prefill_chunk`（射影 + RoPE + `mtp_kv_cache`/`mtp_idx_cache` 書込）が走っており、`10K` で `+9 ms`、`64K` で `+45 ms` のオーバーヘッドに加え、Decode 時の MTP 層も `pos > 2048` の重い DSA（64-head Indexer + Radix Top-2048）を実行していた。
  2. `compute-sanitizer --tool memcheck` により、`mla_part_out`/`mla_part_m`/`mla_part_l` が `16` スプリット分しか確保されていないのに `run_mla_dsa`/`run_mla_dsa_dpos` が `split_k = 20` で書き込み（256 KB 範囲外書込）していたバグを検出。
- **実施した修正・最適化**:
  - `mla_part_out`/`mla_part_m`/`mla_part_l` の確保サイズを `16 → 32` スプリット分に修正（`compute-sanitizer` `memcheck` 0 errors / `initcheck` 0 errors 確認）。
  - `STRATA_MTP_SKIP_PREFILL`（デフォルト `1`）を導入。Prefill 時は `forward_prefill_chunk(..., store_h_nextn=false)` として `--no-mtp` と 100% 同一の最終トークンのみ `output_norm` 経路に切り替え、`forward_mtp_prefill_chunk` を完全にスキップ。
  - Decode 側の MTP 位置カウンタ `mtp_pos` を連続管理（スキップ時は `0` 開始、クールダウン時は進めない）することで、未初期化スロット読込を防ぎつつ長コンテキストでも MTP 層を超軽量な Dense Attention で動作させた。
- **実測結果（100% GPU / 100% 無劣化）**:
  - **10K Prefill**: `NO-MTP 2,499.6 ms (4,096.7 tok/s)` / `SKIP=0 2,508.8 ms (4,081.7 tok/s)` → **`SKIP=1 2,498.7 ms (4,098.2 tok/s)`**（Prefill オーバーヘッド完全ゼロ）
  - **64K Prefill & Decode (`--max-new 32`)**:
    - `NO-MTP`: Prefill `20,318.1 ms (3,225.5 tok/s)` / Decode `113.96 tok/s`
    - `MTP-4 SKIP=0`: Prefill `20,363.1 ms (3,218.4 tok/s)` / Decode `125.33 tok/s` (`draft 25.7 ms`, acc `89.5%`)
    - **`MTP-4 SKIP=1`**: Prefill **`20,305.6 ms (3,227.5 tok/s)`** / Decode **`126.39 tok/s`**（`draft 12.9 ms` へ **2.0× 高速化**、acc `88.2%`、**32/32 トークン完全一致**）
  - **Short (`6 tok`, 256 生成)**: `SKIP=0 224.8 tok/s` (`99.0%` acc) / `SKIP=1 198.0 tok/s` (`91.7%` acc) — 短文プロンプトで先頭から最大受理率を優先したい場合は `STRATA_MTP_SKIP_PREFILL=0` で切替可能。

### Phase 28b: MTP Prefill 自動切替（512 トークン閾値）+ MTP キャッシュ省 VRAM 化
- **実装**:
  - `STRATA_MTP_SKIP_PREFILL` 未設定（デフォルト）を **自動切替** に変更：`prompt_len <= 512` では `prefill=full`（短文最高速）、`prompt_len > 512` では `prefill=skip`（Prefill オーバーヘッド完全ゼロ＋長文 Draft 半減）。
  - `mtp_kv_cache` / `mtp_idx_cache` の確保上限 `mtp_kv_cap` を `max_ctx` 全域から `std::min(max_ctx, std::max(8192, max_new + 1024))`（11.0 MiB）へ、`pf_h_nextn` を `5120 → 512` 行（`50 → 5 MiB`）へ削減し、Decode ループに `mtp_pos + k_lim >= mtp_kv_cap` の安全フォールバックを追加。
- **実測結果**:
  - **Short (`6 tok`, 256 生成, デフォルト)**: 自動で `prefill=full` → **`224.56 tok/s`**（受理率 `99.0%`, 256/256 完全一致）
  - **10K (`10240 tok`, デフォルト)**: 自動で `prefill=skip, kv_cap=8192` → Prefill **`4,066–4,098 tok/s`**
  - **VRAM 限界テスト (`max_ctx = 458,752` = 448K, MTP ON)**: 従来（全量確保）は **OOM** → 今回（`kv_cap=8192`）は約 **650 MiB** 節約し **100% GPU で起動・推論成功**。

### Phase 29: `--kv-q8`（MLA KV のみ Q8_0 量子化 + Indexer 無劣化 FP16 維持）による V100 32GB 100% VRAM 1M コンテキスト起動達成
- **設計（ユーザー承認によるオプトイン `--kv-q8`、デフォルトは 100% 無劣化 FP16 を維持）**:
  - 本体 8 層の MLA KV キャッシュ (`c_KV` 512 + `k_PE` 64 = `576` 要素 = 18 ブロック × 32) のみ対称 Q8_0 (`612 B/tok`, FP16 `1,152 B/tok` 比 **-46.9%**, 1M で `9.00 GiB → 4.78 GiB`) へ圧縮。
  - Indexer キャッシュ (`idx_k` 128, 1M で `2.00 GiB`) と MTP KV キャッシュ (`kv_cap=8192`, `11 MiB`) は **無劣化 FP16 のまま維持**し、Top-2048 選択精度を完全保持。
  - 専用カーネル 6 本を実装（`k_store_kv_q8`, `k_store_kv_batch_q8`, `k_dequant_kv_q8_to_f16`, `k_flash_mla_sparse_wmma_q8`, `k_mla_sparse_attn_splitk_4h_q8`, `k_mla_sparse_attn_splitk_4h_batch_dpos_q8`）。
  - 併せて `idx_dots`（1M で `256 MiB`）を `--profile` 時のみ遅延確保とし、`max_ctx > 262144` では `pf_chunk_cap = 1920`（スクラッチ `-1.75 GiB`）へ自動縮小。
- **実測結果（Tesla V100 32GB / 100% GPU / 100% VRAM）**:
  - **1M (`--max-context 1048576 --kv-q8`)**: **`--no-mtp` (`141.05 tok/s`) および `--mtp-spec 4` (`142.69 tok/s`, MTP-1 100%, 16/16 一致) の両方で V100 32GB 100% VRAM 起動・推論成功**。
  - **10K (`--bench-ctx 10240 --no-mtp`)**: FP16 `4,094.6 / 117.68 tok/s` vs `--kv-q8` **`3,932.1 / 117.11 tok/s`**。
  - **`compute-sanitizer --tool memcheck` (`--bench-ctx 2200 --kv-q8 --mtp-spec 4`)**: **0 errors**。

### Phase 30–31: Inkling2 技術移植 — Volta ネイティブ `HMMA.884` Fused Grouped MoE (`BM=128`) + 直接 PTX `HMMA.884` Flash-Indexer + `pf_phase_arena` + `--serve` Prefix Cache
- **参考元**: `engine/src/kernels/cuda/iq_kernels.cu` (`wmma_grouped_128_kernel`, Round 7/9) および `engine/src/inkling2/inkling2_kernels.cuh` (Round 6 `mma.sync.aligned.m8n8k4.row.col` + `LDS.128`)
- **実装**:
  1. **Volta ネイティブ `HMMA.884` Fused Grouped MoE Prefill (`BM=128`, 0 D2H 同期, 0 FP16 重み書出)**:
     - `k_moe_build_tiles_bm64`（`BM=128` タイルリストを GPU 上で生成し、30 層分の `cudaStreamSynchronize` + D2H コピーを完全撤廃）。
     - `k_moe_prefill_gu_swiglu_hmma_q4k`: `Q4_K` Gate+Up のオンザフライデクアント＋`HMMA.884`＋レジスタ内 SwiGLU+Clamp→FP16 出力を **1 起動**に融合（SMEM `36.9 KB` → 2 blk/SM）。
     - `k_moe_prefill_down_hmma<12|14>`: `Q4_K`/`Q6_K` Down のオンザフライデクアント＋`HMMA.884`＋重み付き `atomicAdd` 直接 `pf_ffn_out` 出力を **1 起動**に融合（`~70 GB/チャンク` の FP16 重み往復と 34,560 回の cuBLAS/dequant 起動を完全消滅）。
  2. **直接 PTX `HMMA.884` + `LDS.128` Flash-Indexer (`k_flash_indexer_wmma_f16`)**:
     - C++ `wmma::mma_sync` を `hmma_m8n8k4_rc` + `uint4` (`LDS.128`) へ置換。
  3. **共有 `pf_phase_arena`（`-1.85 GiB` VRAM）+ `--serve` GDN/KV Prefix Cache**:
     - 1M コンテキストのまま `pf_chunk_cap` を `1920 → 4096` へ引き上げ、Host RAM `~50 MiB` の GDN 状態チェックポイントによりマルチターン Prefix Cache を実現。
- **実測結果（Z170 Pc / V100 32GB / 100% GPU）**:
  - **実コード 10K (`10,240 tok`, 192 エキスパート全活性, `--kv-q8`)**: `pf_moe_routed_tc` **`3,232.3 → 937.3 ms` (3.45×)**、全体 **`2,016.2 → 3,674.8 tok/s` (+82.3%)**（トークン完全一致）。
  - **1M サーバー HTTP API 実コード (`18,042 tok`, コールド初回)**: **`3,358.8 tok/s`**（`5.37 s`、当初 1M 時の `~1,046 tok/s` から **3.21×**、Inkling-2-Mini V100 実文 `2,950–3,195 tok/s` を超過）。
  - **1M サーバー Turn 2 Prefix Cache (`18,084 tok`)**: **`cached_tokens = 18,042` (99.8% 再利用)**、差分 42 tok を **`170.5 ms`（0.17 秒）** で処理。
  - **合成 10K (`--bench-ctx 10240`, 無劣化 FP16)**: **`4,120.2 tok/s`**（自己ベスト更新、8/8 完全一致）。
  - **64K `pf_mla_indexer`**: `6,141 → 5,842.9 ms` (`-298 ms`)。

## Phase 32 — 1Cat-vLLM Inspired Volta Optimizations (Indexed MoE + SM70 Pipelining + PLD/MTP Hybrid + 128-bit uint4 Verify)
- **Date**: 2026-11-30 | **GPU**: Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.9)
- **Changes**:
  1. **Indexed MoE Prefill (1Cat PR #390) + Arena Shrink**: `k_moe_prefill_gu_swiglu_hmma_q4k` reads `pf_x_f16` directly via `exp_tok` (eliminating `k_gather_rows_f32_to_f16` and `pf_moe_x_f16`), and `pf_moe_h16` reuses `pf_ffn_gate` after shared expert, cutting `pf_arena` by **-480 MiB VRAM** at 1M context and raising `pf_chunk_cap` to `5120`.
  2. **SM70 Software Pipelining (1Cat FlashAttention-V100)**: `Q4KSub16Prefetch` in `k_moe_prefill_gu_swiglu_hmma_q4k` and `k_moe_prefill_down_hmma<12|14>` overlaps next K-tile `__ldg` weight fetches with current `HMMA.884` MMA instructions.
  3. **Adaptive Prompt Lookup / Suffix-Match Drafter (`PromptSuffixDrafter`) + MTP-4 Hybrid (1Cat PR #366 + Inkling2 PLD)**: Zero-VRAM, ~10 us CPU single-pass scan over recent history (up to 16K tokens) for longest suffix match (`4..8` tokens), proposing up to `k=7` tokens into `forward_verify_graphed<B>` before falling back to confidence-gated MTP-4 (`STRATA_NO_PLD=1` opt-out). Keeps `mtp_pos` / `mtp_kv` contiguous without incrementing on PLD steps.
  4. **Small-Batch Verify (`B=2..8`) 128-bit `uint4` Coalesced Q4_K Loads (1Cat PR #268)**: Upgraded `k_gemv_q4k_q81_vec_f32<B>` and `k_moe_q4k_gate_up_swiglu_dedup_b4<B>` to 8 threads/row (`16 rows/CTA`, `block=128`), issuing a single coalesced `LDG.E.128` (`uint4`) per 32 weights (both low and high nibbles), cutting weight load transactions 4× and doubling SMEM activation reuse.
- **Verified Results**:
  - **Synthetic 10K Prefill (`--bench-ctx 10240`, FP16)**: **`4,226.85 tok/s`** (`2,422.6 ms`, up from `4,120.2 tok/s`), **8/8 exact match**.
  - **Real-Code 10K Prefill (`10,240 tok`, `--kv-q8`)**: **`3,681.6 tok/s`** (`2,781.4 ms`), **4/4 exact match**.
  - **Code-Edit Decode (`256 new`, `--mtp-spec 4`)**: `B=1` `139.48 tok/s` -> `MTP-4` `146.17 tok/s` (+5.3% from `uint4` Verify) -> **`PLD + MTP-4 + uint4` `181.35 tok/s`** (**+30.0%**, `pld_acc = 107/109 = 98.2%`).
  - **Short 64-tok Parity (`--tokens 1,2,3,4,5`)**: **64/64 exact match**, `pld_acc = 18/18 (100%)`, `145.88 -> 153.85 tok/s`.
  - **`compute-sanitizer --tool memcheck` (`--bench-ctx 2200 --kv-q8 --mtp-spec 4`)**: **0 errors**.

## Phase 33 — Telemetry-Driven Decode Optimization (8-Head Warp-Per-Head int4 Q8_0 Split-K MLA + Parallel 256-Thread Radix Pick)
- **Date**: 2026-11-30 | **GPU**: Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.9)
- **Reproducible Telemetry Tooling**: Added `scripts/gigachat4_kernel_telemetry.sh`, `docs/tips_cuda_kernel_telemetry_workflow.md`, `docs/gigachat4_kernel_telemetry_baseline.md`, and `docs/gigachat4_kernel_telemetry_phase33.md`.
- **Changes**:
  1. **8-Head Warp-Per-Head 128-bit `int4` Q8_0 Split-K MLA (`k_mla_sparse_attn_splitk_4h_q8` & `batch_dpos_q8`)**: Replaced 4-head `char2` + 2-barrier/tok SMEM-reduction kernel with 8-head warp-per-head, 4-token SMEM-staged (`LDG.E.128` `int4`), pure-register bit-shift unpacking + warp-shuffle dot reduction (`0.5` barriers/tok, 2× less HBM KV traffic, exact 80 CTAs = 100% V100 SM saturation).
  2. **Parallel 256-Thread Prefix-Sum `k_radix_pick_bin`**: Replaced 1-thread serial 256-bin scan + clear with 256-thread warp+block inclusive prefix sum (`<<<1, 256>>>`) + coalesced `hist` zeroing.
- **Verified Before/After (Reproducible `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp`, MTP=OFF, temp=0)**:
  - `k_mla_sparse_attn_splitk_4h_q8`: **`111.8 μs/call (0.894 ms/tok)` → `71.4 μs/call (0.571 ms/tok)`** (**1.57× faster**, `-0.323 ms/tok`).
  - `k_radix_pick_bin`: **`9.3 μs/call (0.299 ms/tok)` → `1.8 μs/call (0.058 ms/tok)`** (**5.17× faster**, `-0.241 ms/tok`).
  - **Decode GPU Total (64 tok, `ctx=10240`)**: **`8.076 → 7.516 ms/tok`** (**`-0.560 ms/tok`**, **+7.5% GPU speedup**).
  - **Production CUDA-Graph Decode (`ctx=10240`)**: **`118.79 → 123.44 tok/s`** (**+3.9% wall-time**); Short 16-tok FP16 vs Q8_0: **16/16 exact match**.

## Phase 34 + 35 — Telemetry-Driven Prefill & Decode Optimization (B=1 uint4 MoE + Fused GatedNorm->Q8_1 + Q6_K SM70 Pipelining + Vectorized Flash-MLA Q8_0)
- **Date**: 2026-11-30 | **GPU**: Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.9)
- **Changes**:
  1. **Decode `B=1` 128-bit `uint4` 9-Expert MoE (`k_moe_q4k_gate_up_swiglu_9exp_f32` & `k_moe_down_combine_9exp_q4k_u4_f32`)**: Upgraded to 8 threads/row (`16 rows/CTA`, `block=128`), `LDG.E.128` (`uint4`) coalesced Q4_K loads (4× fewer weight loads, 4×–8× better SMEM activation reuse, zero final sync on Q4_K Down).
  2. **Decode Fused `gated_rmsnorm` → `Q8_1` (`k_gated_norm_down_apply_vec4_f32`)**: Added optional `Q81BlockDev* out_q8_1` direct quantization inside the 32-element block, eliminating **57 `native_quantize_q8_1_kernel` launches/tok** (dropping total Decode launches from `1,041.0 → 984.0 / tok`).
  3. **Prefill Q6_K HMMA MoE Down (`k_moe_prefill_down_hmma<14>`)**: Replaced 32× byte `memcpy` loads with 16-bit `__ldg(uint16_t*)` + **SM70 Software Pipelining** (`Q6KSub16Prefetch` overlapped with `HMMA.884`).
  4. **Prefill Flash-MLA Q8_0 (`k_flash_mla_sparse_wmma_q8`)**: Replaced 18-iteration `int8_t` `LDG.E.S8` + `STS.16` dequant loop with unpredicated `4× char4 (LDG.E.32 + uint2 STS.64) + 1× char2` (5 iterations, zero shuffles/branches).
  5. **Prefill GDN (`k_gdn_step_multi_4col_f32`)**: Added 8-token cooperative SMEM prefetch (`BT=8`).
- **Verified Before/After (Reproducible `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp`, MTP=OFF, temp=0)**:
  - `k_moe_prefill_down_hmma<Q6_K>`: **`195.02 ms` → `165.05 ms`** (**`-30.0 ms` / -15.4%**).
  - `k_flash_mla_sparse_wmma_q8`: **`470.84 ms` → `443.88 ms`** (**`-27.0 ms` / -5.7%**).
  - **Prefill 10K (`--kv-q8`)**: **`2,529.4 ms (4,048.4 tok/s)` → `2,469.1 ms (4,147.2 tok/s)`** (**`-60.3 ms`**).
  - `k_moe_q4k_gate_up_swiglu_9exp_f32`: **`0.975 → 0.851 ms/tok`** (**`-0.125 ms/tok`**, 1.15×).
  - `k_moe_down_combine_9exp_q4k_u4_f32`: **`0.392 → 0.341 ms/tok`** (**`-0.051 ms/tok`**, 1.15×).
  - `native_quantize_q8_1_kernel`: **`114.0 → 57.0 calls/tok`** (**-57 launches/tok**, total Decode launches **`1,041 → 984 / tok`**).
  - **Decode 10K (`B=1`, MTP=OFF, CUDA-Graph)**: **`118.79 → 127.15 tok/s`** (**`8.076 → 7.303 ms/tok` GPU, +10.6% GPU / +7.0% wall-time vs Phase 32 baseline**); Short `B=1` `139.48 → 144.94 tok/s`.
  - **Parity**: Short 16-tok FP16 & Q8_0 **16/16 exact match**.

## Phase 36 — Q6_K 16-bit __ldg + 4-Row/CTA MoE Down Combine (B=1 & Verify)
- **Date**: 2026-11-30 | **GPU**: Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.9)
- **Changes**:
  1. **`ldg_u2_align2` (16-bit `__ldg` for Q6_K)**: Replaced 8-byte `memcpy` (which expanded to 1-byte `LDG.E.U8` loads) with 16-bit `__ldg(uint16_t*)` in `dot_q6k_q81_warp`, `k_gemv_q6k_q81_vec_f32`, and `k_moe_down_dedup_scatter_b4` (halves global load instructions for Q6_K across both `B=1` Decode and `B=2..8` Verify).
  2. **4-Row/CTA `k_moe_down_combine_9exp_f32`**: Upgraded from 2 rows/CTA (2 warps/row + `s_half` sync) to 4 rows/CTA (1 warp/row, `grid = (n_embd + 3)/4`, zero final `__syncthreads()`, 2× less `act_q8_1` SMEM traffic).
  3. **Negative-result roofline tests (reverted via telemetry)**: Verified that on-the-fly `k_dense_prefill_hmma<12|14>` at `T=5120` (40 M-tiles) is slower than dequant-once + cuBLAS (`2,679.7 vs 2,439.1 ms`), and `k_gemv_q4k_q81_vec_f32<1>` is slightly slower than `native_q4_k_mmvq_kernel` on `B=1`; reverted both cleanly.
- **Verified Before/After (Reproducible `--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp`, MTP=OFF, temp=0)**:
  - `k_moe_down_combine_9exp_f32<Q6_K>`: **`39.05 ms (0.610 ms/tok, 40.7 μs)` → `27.29 ms (0.426 ms/tok, 28.4 μs)`** (**1.43× faster, `-0.184 ms/tok`**).
  - **Decode 10K (`B=1`, CUDA-Graph, MTP=OFF)**: **`127.15 → 129.80 tok/s`** (**`7.303 → 7.142 ms/tok` GPU**; **+9.3% wall-time / +13.1% GPU vs Phase 32 baseline `118.79 tok/s`**).
  - **Parity**: Short 16-tok FP16 & Q8_0 **16/16 exact match**.

## Phase 37 — Algorithmic Overhaul: Chunkwise Parallel WY-Representation Gated DeltaNet (C=64) on Volta PTX HMMA.884
- **Date**: 2026-11-30 | **GPU**: Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.9)
- **Changes**:
  - Added `engine/src/gigachat4/gigachat4_gdn_chunk.cuh` implementing 2-stage Chunkwise WY Gated DeltaNet (`C=64`, `STRATA_NO_CHUNK_GDN=1` opt-out) with **0 extra VRAM** (reuses dead `pf_qkv` 160 MiB buffer for `W, U, K_dec_T, M, L, gamma_end` = 140.65 MiB):
    1. **`k_gdn_chunk64_wy_prep`** (`dim3(32, n_chunks)`, `256` threads): Computes intra-chunk `K@K^T` & `Q@K^T` via Volta PTX `HMMA.884`, performs **2-level 16→32→64 parallel block triangular inversion** (`T = A^-1` in FP32 with only 5 CTA barriers vs 128), computes `W = T(beta*Gamma*K)` and `U = T(beta*V)` via `HMMA.884`, and writes pre-transposed `buf_K_dec_T[128_k, 64_t]`.
    2. **`k_gdn_chunk64_state_recur`** (`dim3(32, 2)`, `256` threads): Holds FP32 state `S[64_v, 128_k]` 100% in `HMMA.884` accumulator registers across all 80 chunks (0 HBM state traffic), computes `D = U - W S^T`, `O = scale * (Q_dec S^T + M D)`, and `S <- gamma_end S + D^T K_dec` via `HMMA.884` with 128-bit `uint4` coalesced `K_dec_T` loads.
- **Verified Results**:
  - **GDN Recurrence (10K `nvprof`)**: `k_gdn_step_multi_4col_f32` `244.69 ms` → **`k_gdn_chunk64_wy_prep` `90.58 ms` + `k_gdn_chunk64_state_recur` `69.05 ms` = `159.63 ms`** (**1.53× faster, `-85.06 ms`**).
  - **Prefill 10K (`--kv-q8`)**: **`2,529.4 ms (4,048.4 tok/s)`** (Baseline) → **`2,386.6 ms (4,290.63 tok/s)`** (**`-142.8 ms` / +6.0%**); GPU `2,356.9 ms (4,344.6 tok/s)`.
  - **Prefill 10K (FP16)**: **`2,309.6 ms (4,433.73 tok/s)`**.
  - **Prefill 64K (`--bench-ctx 65536 --kv-q8`)**: `20,931.7 ms (3,130.9 tok/s)` → **`20,004.5 ms (3,276.1 tok/s)`** (**`-927.2 ms`**, `pf_gdn_recurr` `1,780.3 → 1,236.8 ms` = **-30.5%**).
  - **Parity & Safety**: Partial-chunk `p2` (116 tok) **16/16 bit-exact match** vs serial GDN; `compute-sanitizer --tool memcheck` **0 errors**.

## Phase 38 (2026-11-30) — Full-1M 4-gram PLD + Single-CTA Exact Top-K + Opt-In Skip Softmax + Roadmap
- **Phase 38a (Lossless, 0 VRAM)**: Upgraded `PromptSuffixDrafter` to an $O(1)$ incremental 4-gram rolling-hash suffix index (`HT_BITS=20`, 8 MB host RAM) covering all 1,048,576 tokens in `< 1 μs`.
- **Phase 38b (Lossless, Bit-Exact)**: Added `k_gvr_exact_topk_single_cta` (512-thread, 2048-bin SMEM 3-pass exact radix Top-K inspired by TensorRT-LLM GVR `arXiv:2604.22312`) replacing 11 global-memory radix launches per MLA layer with 1 launch (`STRATA_NO_GVR=1` opt-out; auto-fallback to multi-CTA radix for `> 131,072`).
  - Reproducible telemetry (`--bench-ctx 10240 --max-new 65 --kv-q8 --no-mtp`):
    - Decode launches/tok: **`984.0 → 904.0`** (`-80` launches/tok)
    - Decode wall speed: **`129.80 → 132.10 tok/s`** (`493.0 → 484.5 ms`)
    - `k_gvr_exact_topk_single_cta`: `0.1837 ms/tok` (`23.0 μs/call`)
- **Phase 38c (Opt-In Trade-Off, Default OFF)**: Added `STRATA_SKIP_SOFTMAX` (BLASST Skip Softmax, default `0.0f`) to `k_flash_mla_sparse_wmma_q8`. Empirical A/B at 10K (`TH=0,2,4,6,10,15,20`) showed `0 ms` speedup because GigaChat4's Lightning Indexer already prunes to Top-2048 and 32-head shared tiles rarely have all 32 heads below threshold simultaneously.
- **Verification**: `compute-sanitizer --tool memcheck` **0 errors**; GVR vs Radix bit-exact parity confirmed; saved `docs/gigachat4_kernel_telemetry_phase38.md` and `docs/gigachat4_lossless_vs_approx_roadmap.md`.

## Phase 39 (2026-11-30) — Hardware-Cooperative 4-in-1 Pair Norm + Single-Launch Coop Norm + MLA Q8_1 Dedup (-225 launches/tok)
- **Phase 39a (Lossless)**: Added `k_gated_rmsnorm_fused_coop_f32` (`cudaLaunchCooperativeKernel`, 80 CTAs × 128 threads, all 80 SMs active, zero `norm_out` HBM traffic, `STRATA_NO_COOP_NORM=1` opt-out).
- **Phase 39b (Lossless)**: Eliminated 16 redundant `native_quantize_q8_1_kernel` launches/tok in `run_mla_dsa` & `run_mla_dsa_dpos` (reusing `attn_norm` fused Q8_1 + fusing `q_a_norm → Q8_1` for `q_b`, `57 → 41/tok`).
- **Phase 39c (Lossless)**: Added `k_gated_rmsnorm_pair_coop_f32` collapsing all 64 back-to-back pairs (`32 post_attn+ffn`, `31 post_ffn+next_attn`, `1 post_ffn+output`) from **4 launches → 1 hardware-cooperative launch**, computing norm2 RMS on the fly during norm1's residual update and keeping `res_x` in SMEM (`s_val[32]`) for norm2's apply+Q8_1.
- **Measured Results (100% GPU, `compute-sanitizer --tool memcheck` 0 errors, 16/16 exact parity)**:
  - **Decode launches/tok**: `904 → 679 launches/tok` (**`-225 launches/tok`**, `-362` since Phase 32 baseline `1,041`)
  - **10K Decode B=1 (`--kv-q8 --no-mtp`, CUDA Graph)**: `132.10 → 136.32 tok/s` (`484.5 → 469.5 ms`, **+4.22 tok/s**)
  - **Short `p2` Decode B=1 (`--no-mtp`)**: `150.34 → 154.40 tok/s` (`844.8 → 822.5 ms`)
  - **Short 16-tok Decode B=1**: `149.87 → 156.12 tok/s` (`100.1 → 96.1 ms`)

## Phase 40 (2026-11-30) — GDN 1-tok Pipeline Fusion + MLA v_b/idx_q_b Q8_1 Fusion (-64 launches/tok, 99.1% of quantize_q8_1 eliminated)
- **Phase 40a (Lossless)**: Added `k_ssm_conv1d_silu_qk_l2norm_1tok_f32` fusing `k_ssm_conv1d_silu_f32` + `k_gdn_qk_l2norm_batch_f32` with 128-bit `float4` coalesced `w_conv` loads and zero Q/K HBM re-read (`-24 launches/tok`).
- **Phase 40b (Lossless)**: Extended `k_gdn_rmsnorm_gate_f32` to directly emit `Q81BlockDev` per warp (4 warps = 4 exact blocks/head, zero extra `__syncthreads()`) and switched `L.ssm_out` to `linear_q8_1` (`-24 launches/tok`).
- **Phase 40c (Lossless)**: Reused `qr` Q8_1 from `L.q_a_norm` directly in `linear_q8_1(L.idx_q_b, qr, idx_q)` (`-8 launches/tok`).
- **Phase 40d (Lossless)**: Added `k_mla_vb_gate_q4_k_q8_1_f32` (32 rows/CTA = 1 exact Q8_1 block, 8× fewer `s_ctx` loads, fused sigmoid gate + Q8_1) and switched `L.attn_o` to `linear_q8_1` (`-8 launches/tok`).
- **Measured Results (100% GPU, FP16/Q8_0 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **`native_quantize_q8_1_kernel`**: `41.0 → 1.0 calls/tok` (`114.0 → 1.0` since Baseline — **99.1% eliminated!**)
  - **Decode launches/tok**: `679.0 → 615.0 launches/tok` (**`-64 launches/tok`**, **`-426 launches/tok` (-40.9%)** since Baseline `1,041.0`)
  - **10K Decode B=1 (`--kv-q8 --no-mtp`, CUDA Graph)**: `136.32 → 137.83 tok/s` (`469.5 → 464.3 ms`, **+19.04 tok/s (+16.0%)** vs Baseline `118.79 tok/s`)
  - **Short `p2` Decode B=1 (`--no-mtp`)**: `154.40 → 157.01 tok/s` (`822.5 → 808.9 ms`)
  - **Short 16-tok Decode B=1**: `156.12 → 158.72 tok/s` (`96.1 → 94.5 ms`)

## Phase 41 (2026-11-30) — Hardware-Coop MoE Router+Top8 (zero local-mem spill) + 9-Exp MoE Direct Q8_1 (-62 launches/tok, 142.1 tok/s @10K)
- **Phase 41a (Lossless)**: Added `k_moe_router_topk_coop_f32` (`<<<64, 256>>>` hardware-cooperative kernel: 3 experts/CTA = 3× fewer `x` reads + Block-0 192-thread zero-spill SMEM 6-warp Top-8), replacing `k_moe_router_gemv_192b_f32` (`5.0 μs`) + `k_moe_sigmoid_topk_warp_f32` (`9.2 μs` local-mem spill) (`-31 launches/tok`).
- **Phase 41b (Lossless)**: Upgraded `k_moe_q4k_gate_up_swiglu_9exp_f32` to 256 threads/CTA (32 rows/CTA = 1 exact `Q81BlockDev`, 2× fewer `s_xq_u32` SMEM loads) and fused `Q8_1` emission directly into `moe_act_q8_1`, eliminating `k_quantize_q8_1_batch_f32` (`-31 launches/tok`, `-0.080 ms/tok`, zero `moe_act` HBM traffic).
- **Measured Results (100% GPU, FP16 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **Decode launches/tok**: `615.0 → 553.0 launches/tok` (**`-62 launches/tok`**, **`-488 launches/tok` (-46.9%)** since Baseline `1,041.0`)
  - **10K Decode B=1 (`--kv-q8 --no-mtp`, CUDA Graph)**: `137.83 → 142.10 tok/s` (`464.3 → 450.4 ms`, **+23.31 tok/s (+19.6%)** vs Baseline `118.79 tok/s`)
  - **Short `p2` Decode B=1 (`--no-mtp`)**: `157.01 → 162.20 tok/s` (`808.9 → 783.0 ms`)
  - **Short 16-tok Decode B=1**: `158.72 → 164.48 tok/s` (`94.5 → 91.2 ms`)

## Phase 42 + 43 (2026-11-30) — Double-Buffered MLA Split-K=32, Vectorized Prefill Norm/GDN, & Multi-Output 128-bit Q4_K GEMV (148.6 tok/s @10K, 507 launches/tok)
- **Phase 42 (ef09e907e)**: Double-buffered `s_kv4[2][4][32]` + `split_k=32` in `k_mla_sparse_attn_splitk_4h_q8` (`0.580 → 0.483 ms/tok`, `72.5 → 60.4 μs/call`); vectorized `float4` Prefill `k_rmsnorm_batch_f32`, `k_gated_norm_apply_batch_f32`, `k_f32_to_f16`, and fused `k_gdn_rmsnorm_gate_batch_f32`.
- **Phase 43 (Lossless)**: Added `k_gemv_q4k_q81_multi_f32` (128-bit `uint4`, 16 rows/CTA, 8 threads/row, shared `s_xq_u32` in SMEM) fusing 2-way GDN (`attn_qkv + attn_gate`, `-24 launches/tok`), 5-way MLA (`attn_gate + q_a + kv_a_mqa + idx_k + idx_proj`, `-32 launches/tok`), and 2-way Layer-0 FFN (`ffn_gate + ffn_up`, `-1 launch/tok`).
- **Measured Results (100% GPU, FP16 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **10K Decode B=1 (`--kv-q8 --no-mtp`, CUDA Graph)**: `142.10 → 148.57 tok/s` (`450.4 → 430.8 ms`, **+29.78 tok/s (+25.1%)** vs Baseline `118.79 tok/s`)
  - **Decode GPU time / launches**: `6.516 ms/tok`, **`507.0 launches/tok`** (`-534 launches/tok` = **-51.3%** since Baseline `1,041.0`)
  - **Short `p2` Decode B=1**: `162.20 → 166.94 tok/s` | **Short 16-tok**: `164.48 → 170.00 tok/s`
  - **Prefill 10K (`--kv-q8` / FP16)**: `2,387.3 ms (4,289.4 tok/s)` / `2,301.2 ms (4,449.8 tok/s)`

## Phase 44 (2026-11-30) — Zero-Barrier Router Top-8 + Q6_K `ldg_u2_align2` SMEM GEMV + Prefill Fused Coalesced `gate_down+apply` (149.4 tok/s @10K, 4501 tok/s FP16 PF)
- **Phase 44a (Lossless)**: Replaced 16-barrier Block-0 Top-8 in `k_moe_router_topk_coop_f32` with 0-barrier 1-warp SMEM Top-8 (`__syncwarp()`, zero local-mem spill).
- **Phase 44b (Lossless)**: Added `k_gemv_q6k_q81_u2_f32` (8 warps = 8 rows/CTA, `s_xq_u32` shared in SMEM, 16-bit `ldg_u2_align2`) for `W.type == 14 && n_in <= 4096` in `linear_q8_1`.
- **Phase 44c (Lossless)**: Added 100%-coalesced 128×16 `k_gated_norm_down_apply_batch_f32` in Prefill `gated_rmsnorm_batch` (1 thread per contiguous dim, 16× `gate_down` reuse in registers, eliminating `cublasSgemm(gate_down)` + 26.6 GB of `pf_gn_raw` HBM2 traffic!).
- **Measured Results (100% GPU, FP16 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **10K Decode B=1 (`--kv-q8 --no-mtp`, CUDA Graph)**: `148.57 → 149.41 tok/s` (`430.8 → 428.4 ms`, **+30.62 tok/s (+25.8%)** vs Baseline `118.79 tok/s`)
  - **10K Decode B=1 (FP16 KV)**: `136.69 → 141.68 tok/s` (`468.2 → 451.7 ms`, **+4.99 tok/s**)
  - **Short `p2` Decode B=1**: `166.94 → 168.35 tok/s` | **Short 16-tok**: `170.00 → 171.48 tok/s`
  - **Prefill 10K (`--kv-q8`)**: `2,387.3 → 2,366.5 ms` (**`4,327.0 tok/s`**, `-162.9 ms` vs Baseline `2,529.4 ms`)
  - **Prefill 10K (FP16 KV)**: `2,301.2 → 2,275.0 ms` (**`4,501.2 tok/s`**, broke 4,500 tok/s!)

## Phase 45 (2026-11-30) — Zero-Copy Prefill (Eliminated All 126 DtoD Copies / 6.6 GB) + Direct FP16 Norm/GDN Output (4,414 tok/s Q8 / 4,588 tok/s FP16 PF!)
- **Phase 45a (Lossless, Zero-Copy Prefill)**: Eliminated all 64 `pf_x -> pf_res` DtoD copies (`3.35 GB`) by updating `pf_x` in-place in `post_attn_norm` & `post_ffn_norm`, and eliminated all 62 `pf_moe_shared -> pf_ffn_out` DtoD copies (`3.25 GB`) by writing shared expert directly into `pf_ffn_out` (**126 DtoD copies / 6.6 GB HBM2 traffic eliminated**!).
- **Phase 45b (Lossless, Direct FP16 Emission)**: Added direct `__half* out_f16` output to `k_gated_norm_down_apply_batch_f32` (`attn_norm`, `q_a_norm`, `ffn_norm`) and `k_gdn_rmsnorm_gate_batch_f32` (`L.ssm_out`), and fixed `k_f32_to_f16` launch grid for `float4` vectorization.
- **Measured Results (100% GPU, FP16 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **Prefill 10K (`--kv-q8`)**: `2,366.5 → 2,320.1 ms` (**`4,413.6 tok/s`**, **`-46.4 ms`**, `-209.3 ms` vs Baseline `2,529.4 ms`)
  - **Prefill 10K (FP16 KV)**: `2,275.0 → 2,231.8 ms` (**`4,588.3 tok/s`**, **`-43.2 ms`**)
  - **10K Decode B=1 (`--kv-q8` / FP16)**: `148.91 tok/s (429.8 ms)` / `141.68 tok/s (451.7 ms)`
  - **Short `p2` / 16-tok Decode B=1**: `168.55 tok/s` / `171.48 tok/s`

## Phase 46 (2026-11-30) — V100 FP16 Tensor-Core (WMMA 16×16×16) Split-K=64 Decode Flash-MLA Q8_0 (154.9 tok/s @10K!)
- **Phase 46a (Lossless, Tensor-Core Decode Flash-MLA)**: Added `k_mla_decode_splitk_wmma_q8` (`<<<64, 256>>>`, 87,040 B SMEM): at `top_k = 2048` and `split_k = 64`, each of 64 CTAs on 80 SMs processes **exactly ONE 32-key tile** using V100 FP16 Tensor Cores (`wmma::mma_sync`, FP32 accumulator, zero online-softmax rescaling loop!) and writes `part_out[split_k, 32, 512]` directly via coalesced `wmma::store_matrix_sync`.
- **Phase 46b (Lossless, Parallel Merge)**: Added `k_mla_decode_merge_wmma_f32` with 2-warp parallel `m_global`/`l_total` reduction and `float2` coalesced reads.
- **Measured Results (100% GPU, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **10K Decode B=1 (`--kv-q8 --no-mtp`, CUDA Graph)**: `148.91 → 154.91 tok/s` (`429.8 → 413.2 ms`, **`-16.6 ms` / `+6.00 tok/s`** in one shot; **`+36.12 tok/s (+30.4%)`** vs Baseline `118.79 tok/s`!)
  - **Prefill 10K (`--kv-q8`)**: `2,320.7 ms (4,412.5 tok/s)` maintained

## Phase 48–49 (2026-11-30) — Zero-Reconvert Prefill MoE (4,605 tok/s FP16 PF) + V100 Tensor-Core WMMA Decode Flash-MLA FP16 KV (155.6 tok/s FP16 Decode!)
- **Phase 48c (Lossless, Zero-Reconvert Prefill MoE)**: Reordered `k_moe_prefill_gu_swiglu_hmma_q4k` before `L.ffn_down_shexp` so routed MoE reuses `pf_x_f16` emitted by `ffn_norm`, eliminating 62 redundant `k_f32_to_f16` conversions (`3.2 GB` HBM2 traffic, `-9 ms`).
- **Phase 49 (Lossless, V100 FP16 Tensor-Core Decode Flash-MLA for Default FP16 KV)**: Added `k_mla_decode_splitk_wmma_f16` (`<<<64, 256>>>`, 128-bit `uint4` coalesced FP16 KV load, 1 tile/CTA at `top_k=2048`, FP32 accumulator) + `k_mla_decode_merge_wmma_f32`.
- **Measured Results (100% GPU, FP16 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **10K FP16 KV Decode B=1 (Default Lossless)**: `141.68 → 155.59 tok/s` (`451.7 → 411.3 ms`, **`+13.91 tok/s`** in one shot — now faster than Q8_0!)
  - **10K `--kv-q8` Decode B=1**: **`155.08 tok/s` (`412.7 ms`)** (`+36.29 tok/s (+30.5%)` vs Baseline `118.79 tok/s`)
  - **Prefill 10K (FP16 KV)**: **`2,223.6 ms` (`4,605.2 tok/s`)** (broke 4,600 tok/s!)
  - **Prefill 10K (`--kv-q8`)**: **`2,312.5 ms` (`4,428.2 tok/s`)** (`-216.9 ms` vs Baseline `2,529.4 ms`)

## Phase 50 (2026-11-30) — Prefill 1-Launch SMEM Exact Top-K (-3,328 launches) + 1-Shot Dense KV Dequant + Fused Conv1D+L2Norm (4,516 tok/s Q8 / 4,684 tok/s FP16 PF!)
- **Phase 50c (Lossless)**: Added `k_gvr_exact_topk_batch_cta<<<sub_T, 512>>>` replacing 9 global-memory radix launches per `sub_T` with 1 launch (`-3,328` launches in 10K Prefill, zero global atomics, saturates all 80 SMs).
- **Phase 50d (Lossless)**: Moved dense KV `k_dequant_kv_q8_to_f16` to run once per MLA layer instead of 32× per `sub_T` loop (`256 → 8` calls).
- **Phase 50e (Lossless)**: Added `k_ssm_conv1d_silu_qk_l2norm_batch_f32` fusing Prefill Conv1D + SiLU + Q/K L2-Norm with 128-bit `float4` coalesced `w_conv` loads (eliminated `k_gdn_qk_l2norm_batch_f32` 12.4 ms).
- **Measured Results (100% GPU, FP16 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **Prefill 10K (`--kv-q8`)**: `2,312.5 → 2,267.6 ms` (**`4,515.8 tok/s`**, **`-44.9 ms`**, **`-261.8 ms (+11.5%)`** vs Baseline `2,529.4 ms`)
  - **Prefill 10K (FP16 KV)**: `2,222.8 → 2,186.1 ms` (**`4,684.2 tok/s`**, **`-36.7 ms`** — 316 tok/s from 5,000 tok/s!)
  - **10K Decode B=1 (FP16 KV / `--kv-q8`)**: **`155.56 tok/s` (`411.4 ms`)** / **`155.27 tok/s` (`412.2 ms`)**
  - **Short 16-tok Decode B=1**: **`171.5+ tok/s`**

## Phase 51b–56b (2026-11-30) — 5,000+ tok/s Prefill Breakthrough (5,006 tok/s FP16) & 166.5 tok/s 10K Decode / 182.5 tok/s Short (411 launches/tok, 100% Lossless!)
- **Phase 51b (Lossless)**: Added 2nd non-blocking CUDA stream `st_idx` inside CUDA Graph for MLA Decode (`run_mla_dsa_dpos`), overlapping non-cooperative Indexer + `k_gvr_exact_topk_single_cta` concurrently with `kv_a_norm + store_kv + k_b` on `st`, plus 2-way Q4_K `L.q_b + L.idx_q_b` fusion (`155.56 → 157.34 tok/s`).
- **Phase 52a (Lossless)**: Added register-prefetch software pipelining to Prefill `k_flash_mla_sparse_wmma_f16` & `k_flash_mla_sparse_wmma_q8` (eliminated `sh_idx` sync + overlapped HBM2 KV gather with WMMA compute, `-38.8 ms` FP16 / `-20.3 ms` Q8 → `4,768.7 tok/s` FP16).
- **Phase 52b (Lossless)**: Enabled Volta `sm_70` in `dequant_wide_on()` (`engine/src/kernels/cuda/dequant_bf16.cu`, bitwise identical 128-bit coalesced dequant: `109.7 → 24.1 ms`, `-83.5 ms`!) + `kh=1` register prefetch in `k_flash_indexer_wmma_f16` (`129.3 → 118.4 ms`) → `4,982.2 tok/s` FP16 PF / `4,753.5 tok/s` Q8 PF.
- **Phase 53a (Lossless)**: Replaced `nvcuda::wmma` Score GEMM in `k_flash_mla_sparse_wmma_f16/q8` with direct PTX `hmma_m8n8k4_rc` + `LDS.128` → **broke 5,000 tok/s Prefill (`5,003.0–5,006.2 tok/s`, `2,045.5–2,046.8 ms`)!**
- **Phase 55a (Lossless)**: Added zero-overfetch 16-thread `dot_q6k_q81_t16_noreduce` (loads every `ql`/`qh` byte once, 2.67× less L1 traffic) for `k_gemv_q6k_q81_u2_f32` (16 rows/CTA) and `k_moe_down_combine_9exp_f32` (8 rows/CTA, single final reduction) → `157.3 → 160.60 tok/s` (`+3.3 tok/s`).
- **Phase 55c (Lossless)**: 4-way GDN Q4_K fusion `{attn_qkv, attn_gate, ssm_alpha, ssm_beta}` + inline `alpha/beta` computation inside `k_gdn_step_1tok_direct_f32` (eliminated all 24 `k_gdn_alpha_beta_q4k_fused_f32` launches, `-24 launches/tok`) → `160.6 → 164.80 tok/s` (`+4.2 tok/s`).
- **Phase 56b (Lossless)**: 6-in-1 fused MLA Indexer prep `k_mla_idx_prep_dpos_f16` (`-40 launches/tok` on `st_idx`) + 3-in-1 fused `k_mla_split_q_rope_qk_dpos_f32` (`-16 launches/tok` on `st`) → **`411 launches/tok` (`-60.5%` vs Baseline `1,041`)**, **`166.53 tok/s` 10K Decode**, **`182.54 tok/s` Short 16-tok**!
- **Measured Results (100% GPU, FP16 16/16 exact parity, `compute-sanitizer --tool memcheck` 0 errors)**:
  - **Prefill 10K (FP16 KV, Default Lossless)**: **`2,045.5–2,047.0 ms` (`5,002.5–5,006.2 tok/s`)** (**5,000 tok/s GOAL ACHIEVED!**, `-139 ms` vs Phase 50)
  - **Prefill 10K (`--kv-q8`)**: **`2,154.2 ms` (`4,753.5 tok/s`)** (`-375.2 ms (+17.4%)` vs Baseline `2,529.4 ms`)
  - **10K Decode B=1 (`--kv-q8` / FP16 KV)**: **`166.53 tok/s` (`384.3 ms`)** / **`166.34 tok/s` (`384.7 ms`)** (`+47.74 tok/s (+40.2%)` vs Baseline `118.79 tok/s`!)
  - **Short 16-tok Decode B=1 (FP16 KV)**: **`182.54 tok/s` (`82.2 ms`)** (`5-tok TTFT: 115.0 ms`)

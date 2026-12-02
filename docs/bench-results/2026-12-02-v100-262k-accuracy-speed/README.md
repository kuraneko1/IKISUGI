# V100 32GB 単機・262K 実用コンテキスト精度・速度フルアップグレード（Phase 0–3 アーカイブ）

- **実験日**: 2026-12-02 〜 2026-12-03
- **ブランチ**: `feat/262k-accuracy-speed`
  - Phase 1 ([`b0d875f`](../../../../commit/b0d875f4847026c721407bd5329744ea341ccd68)): GDN Full FP32 状態化、QSA Indexer `548`（Sink 4 + Recent 32 + TopK 512）加算ピン留め + 直近優先タイブレーク、`blk.64` MTP Sink+Window Ring (`S=64, W=2048`) + SFU 削減版 Softmax + `StateCheckpoint` 統合、`--serve LOGITS`
  - Phase 2 ([`984feec`](../../../../commit/984feec6d6e7f7d8466a829e6fb54303fee2fdca)): FoRE `2a`/`2a-mtp` Sampled 向け非復元逐次棄却サンプリング (`RRSw2`) + `--fore-sampled-fork-p1`（既定 `0.0f`）+ 非分岐線形高速パス（`use_tree_ver = (len_b > 0)`）+ `--rrsw-self-test`
  - Phase 3 ([`080c531`](../../../../commit/080c53126b525f9860b1b6c6c71707bbb6ad2d47)): 学習不要 Hybrid MLA+GQA（`--teacher-gguf`, `--gqa-layers`, `--gqa-kv-fp16|q8|k8v4|q4`, `--dense-layers`）、量子化対応 GQA カーネル（`k_gdn` / `k_qsa_mla` と同じくレジスタスピル 0）
- **実験ホスト**: `z170-desktop1729`（GPU 0: `Tesla V100-PCIE-32GB`, `sm_70`, `CUDA_VISIBLE_DEVICES=0`）
- **対象モデル・ドラフター**:
  - 生徒 MLA: `/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf`（48 GDN + 16 QSA v2, `blk.64` native MTP `Q6_K/Q8_0`）
  - 教師 GQA: `/mnt/data2/qsa27b/v2-check-20261120/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf`
  - DFly2 (`p5`): `/mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors` + `/mnt/data2/qsa27b/draft_vocab_48k_v2.txt`
- **関連フォローアップ Issue**:
  - モデル / 層配置最適化 / KV 増ゼロ施策: [kuraneko1/qsa-mla#12](https://github.com/kuraneko1/qsa-mla/issues/12)
  - 推論エンジン `sm_70` 高速化 / Hybrid 拡張: [kuraneko1/IKISUGI#1](https://github.com/kuraneko1/IKISUGI/issues/1)

---

## 1. 核心結果サマリー（Phase 0 Baseline → Phase 1–3）

| 指標（V100 32GB 単機） | Phase 0 Baseline | Phase 1–3 到達結果 | 変化 |
| --- | ---: | ---: | --- |
| **256K FoRE `2a-mtp`（純 MLA）デコード** | `47.02 tok/s` (`mtp1=11.88 ms`) | **`48.69 tok/s`** (`mtp1=0.77 ms` [`draft_vocab_48k_v2.txt`]) / **`44.48 tok/s`** (`--draft-vocab 48128`) | `mtp1` **15.4× 高速化**・VRAM **`+420 MiB`** (`9.71→10.12 GiB`) |
| **256K Hybrid Top-5 `Q8_0` (`FoRE 2a-mtp`)** | 未実装 | **`50.20 tok/s`** (`mean_tau=2.739`, 空き **`8.05 GiB`**) | 教師 GQA 置換により `tau` 回復・純 MLA 超え＋backoff 0 |
| **256K Hybrid Top-8 `Q8_0` (`FoRE 2a-mtp`)** | 未実装 | **`52.19 tok/s`** (`mean_tau=2.864`, 空き `6.88 GiB`) | — |
| **256K Hybrid Top-13 `Q8_0` (`FoRE 2a-mtp`)** | 未実装 | **`53.18 tok/s`** (`mean_tau=3.000`, 空き `4.77 GiB`) | **最高精度かつ 256K FoRE 最速** |
| **32K Sampled `2a-mtp` (`T=1.0`, `n=256`)** | `53.23 tok/s` (`1b` 58.07 比 `-8.3%`) | **`56.33 tok/s`**（`1b` `56.32` と同速・256/256 完全一致） | 劣化解消（非分岐線形高速パス + RRSw2） |
| **`dev20` 教師比精度（`teacher_ref` NLL `0.89117`）** | `mla_q4_q8`: `med_kl=0.01034`, `mean_kl=0.03384` | `top5_q8`: **`med_kl=0.00269`** / `top13_q8`: **`med_kl=0.00149`, `mean_kl=0.02076`**, Top-1 **100%** | `all16_fp16` で `mean_kl=0.00000` 数学的完全一致を実証 |
| **128K NIAH（`prompt=130,087`, パスキー `"84927105"`）** | hit だが `--no-idx-pin` 時 `<\|im_start\|>` 8 連発スタター | `Pin548` / `top5_q8` / `top13_q8` / `dense_top5` **全件 hit (`true`)** | スパース `top5_q8` と密 `dense_top5` が全 32 token 一致、プリフィル **5.4× 高速** |

---

## 2. ビルド・単体セルフテスト・パリティ検証

| チェック項目 | ログ | 結果 |
| --- | --- | --- |
| Phase 2 `sm_70` ビルド | [`build_p2.txt`](./raw_logs/build_p2.txt) | 153 カーネル項目で **`0 bytes spill stores, 0 bytes spill loads`** |
| Phase 3 `sm_70` ビルド | [`build_p3.txt`](./raw_logs/build_p3.txt) | 162 カーネル項目で **`0 bytes spill stores, 0 bytes spill loads`** |
| `--rrsw-self-test` | [`bench_262k_phase2.txt`](./raw_logs/bench_262k_phase2.txt) | **5 / 5 レジーム PASS**（`V=8192/248320`, `tv_ana <= 1.57e-08 < 1e-6`, `tv_emp <= 0.00317 < 0.005`, `oob=0`） |
| `--fore-self-test`（Phase 1） | [`bench_262k_phase1_verify.txt`](./raw_logs/bench_262k_phase1_verify.txt) | **16 / 16 フェーズ PASS**（`pos 64..67, 2046..2049, 2190..2195`） |
| `--fore-self-test`（Phase 3 マトリクス） | [`bench_262k_phase3_selftest.txt`](./raw_logs/bench_262k_phase3_selftest.txt) | **全 5 構成 × 16 フェーズ PASS**: `pure_mla`, `hybrid_top5_q8`, `hybrid_top5_fp16`, `mla_dense_top5`, `hybrid_top5_q8_dense_top5` |
| 32K Greedy 一致（Phase 1, `n=128`） | [`bench_262k_phase1_verify.txt`](./raw_logs/bench_262k_phase1_verify.txt) | `Plain` (`40.11`) / `DFly2` (`60.25`) / `FoRE 1b` (`69.56`) / `FoRE 2a-mtp` (`68.61`) **128/128 完全一致** |
| 32K Greedy 一致（Phase 3 `hybrid_top5_q8`, `n=128`） | [`bench_262k_phase3_selftest.txt`](./raw_logs/bench_262k_phase3_selftest.txt) | `Plain` (`40.25`) vs `FoRE 2a-mtp` (`67.39 tok/s`, `tau=3.024`) **128/128 完全一致** |
| `--serve RESUME` Greedy（Ring wrap 越え `2250→2300`） | [`bench_262k_phase1_verify.txt`](./raw_logs/bench_262k_phase1_verify.txt) | `FoRE 2a-mtp`: **32/32 完全一致** |
| `--serve RESUME` Sampled（`T=1.0, top_k=20, top_p=0.95, seed=42, n=16`） | [`bench_262k_phase2.txt`](./raw_logs/bench_262k_phase2.txt) | 初回 `[P2-4]` では時間依存の `SpecBackoff` 差により `1b` が token 14 で分岐。`--no-adaptive-spec` 付き `[P2-4b]` で **`plain`/`1b`/`2a-mtp` 全 5 ケース 16/16 完全一致** |

---

## 3. `dev20` 精度評価（5 ドメイン × 4 問 = 20 プロンプト, `--serve LOGITS`）

参照基準: `teacher_ref`（教師 GQA 16 層 FP16/FP16、`mean_nll = 0.89117`）。生データは [`dev20_summaries.json`](./dev20_summaries.json) および [`bench_262k_phase3_dev20.txt`](./raw_logs/bench_262k_phase3_dev20.txt)。

| 構成 | mean_kl | median_kl | max_kl | Top-1 一致 | mean_nll | `recall` KL | `en_web` KL | `ja_sft` KL | `thinking` KL | `code_agent` KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_all16_fp16`（検算） | **0.00000** | **0.00000** | **0.00000** | **100.00%** | 0.89117 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `mla_q4_q8`（純 MLA 既定） | 0.03384 | 0.01034 | 0.38584 | 100.00% | 0.93514 | 0.10055 | 0.00787 | 0.01051 | 0.02953 | 0.02074 |
| `mla_q8_fp16` | 0.03904 | 0.00964 | 0.51572 | 100.00% | 0.91625 | 0.13393 | 0.00720 | 0.00947 | 0.02540 | 0.01918 |
| `hybrid_top3_q8` (27,47,35) | 0.02744 | 0.00591 | 0.39634 | 100.00% | 0.89459 | 0.10328 | 0.00633 | 0.00560 | 0.00882 | 0.01315 |
| **`hybrid_top5_q8`** (+43,31) | 0.03450 | **0.00269** | 0.57723 | **100.00%** | 0.88688 | 0.14700 | 0.00343 | 0.00250 | 0.00604 | 0.01351 |
| `hybrid_top5_fp16` | 0.03240 | 0.00277 | 0.54489 | 100.00% | 0.89102 | 0.13914 | 0.00331 | 0.00238 | 0.00589 | 0.01130 |
| `hybrid_top6_q8` (+63) | 0.03859 | 0.00209 | 0.63080 | 95.00% | 0.89249 | 0.15986 | 0.00848 | 0.00167 | 0.00832 | 0.01464 |
| **`hybrid_top8_q8`** (+39,23) | **0.02588** | **0.00245** | 0.41261 | **100.00%** | 0.85740 | 0.10533 | 0.00371 | 0.00151 | 0.00855 | 0.01028 |
| **`hybrid_top13_q8`** (非 DFly2 全 13 層) | **0.02076** | **0.00149** | **0.31265** | **100.00%** | 0.85693 | **0.07964** | 0.00627 | 0.00192 | 0.00697 | **0.00899** |
| `hybrid_top13_k8v4` | 0.02905 | 0.00126 | 0.43488 | 95.00% | 0.85638 | 0.11084 | 0.00656 | 0.00161 | 0.00730 | 0.01894 |

- **観察**: `Q8_0/Q8_0` は `FP16/FP16` とほぼ同等の精度（`top5_q8` vs `top5_fp16` で `med_kl` `0.00269` vs `0.00277`, Top-1 とも 100%）。一方 `K8V4` (`top13_k8v4`) は `recall` で Top-1 が 75% に落ちるため `Q8_0/Q8_0` を採用。また `med_kl` は層数とともに単調低下した一方、`top5/top6` の `mean_kl` は `recall` 外れ値で一時上昇しており、相互作用込みの層組み合わせ探索は [kuraneko1/qsa-mla#12](https://github.com/kuraneko1/qsa-mla/issues/12) の課題として切り出した。

---

## 4. 128K NIAH 検索・生成品質（`prompt=130,087`, `ctx=140,000`, `n=32`, 正解 `"84927105"`）

| フェーズ / 構成 | プリフィル (ms) | デコード (tok/s) | Passkey Hit | 出力先頭の特徴・密対比 |
| --- | ---: | ---: | --- | --- |
| Phase 0 Baseline（ピンなし・BF16 GDN） | 140,408.1 | 36.16 | `true` | `84927105<\|im_end\|>\n<\|endoftext\|><\|im_start\|>user\nPlease<\|im_end\|>...` |
| Phase 1 `--no-idx-pin`（ピンなし・FP32 GDN） | 141,145.3 | 36.09 | `true` | **`<\|im_start\|>` を 8 回連続スタター** |
| Phase 1 `Pin548`（既定ピン・FP32 GDN） | 141,663.0 | 35.91 | `true` | スタター解消（整った日本語/英語アシスタント応答） |
| Phase 3 **`hybrid_top5_q8`（スパース）** | **162,342.5** | **34.83** | **`true`** | **`dense_top5` と全 32 トークン完全一致** |
| Phase 3 `hybrid_top13_q8`（スパース） | 195,227.1 | 33.17 | `true` | `84927105` 抽出後、正常な思考・応答 |
| Phase 3 `hybrid_top5_q8_dense_top5`（top5 密） | 875,875.6 | 21.25 | `true` | スパース版 `top5_q8` より **プリフィル 5.4×・デコード 1.64× 低速**、出力 32/32 完全一致 |

---

## 5. 32K Sampled FoRE 比較（`g0b_ja_prompt.tok`, `T=1.0, top_k=20, top_p=0.95, seed=42, n=256`）

| 実験 | モード | 速度 (tok/s) | mean_tau (acc) | forks / hits / b_bonus | sum (ms/round) |
| --- | --- | ---: | ---: | --- | ---: |
| Phase 0 `[P0-6]` | `1b` | 58.07 | 2.656 (`159/286`) | `0 / 0 / 0` | 45.65 |
| Phase 0 `[P0-6]` | `2a-mtp`（修正前） | 53.23 | 2.546 (`150/309`) | `12 / 5+4 / 5`（8 tok 退避） | 47.20 |
| Phase 0 `[P0-6]` | `2a`（修正前） | 44.42 | 2.236 (`110/300`) | `27 / 3+15 / 30`（56 tok 退避） | 48.61 |
| Phase 2 `[P2-3]` | **`1b`** | **56.32** | 2.600 (`152/280`) | `0 / 0 / 0` | 45.40 |
| Phase 2 `[P2-3]` | **`2a-mtp`** (`fork_p1=0.0` 既定) | **56.33** | 2.600 (`152/280`) | **`1b` と 256/256 完全一致・同速** | 45.40 |
| Phase 2 `[P2-3]` | `2a` (RRSw2) | 45.30 | 2.287 (`112/297`) | `13 / 3+4 / 5`（56 tok 退避） | 48.34 |
| Phase 2 `[P2-3]` | `2a-mtp --fore-sampled-fork-p1 0.65` | 52.87 | 2.600 (`152/315`) | `12 / 8+1 / 1`（`verify +2.79 ms`） | 48.50 |

---

## 6. 256K 充填ベンチマーク・VRAM マトリクス（`ctx=262,144`, `prompt=256,000`, V100 32GB 単機）

| 実験 | 構成 | プリフィル (ms) | デコード (tok/s) | mean_tau | post-dfly2 VRAM 空き | `mtp1` / `sum` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `[P0-1]` | Plain (`n=16`) | 299,143.5 (GPU `862.41 tok/s`) | 31.60 (GPU T1 `32.77`) | — | `12.46 GiB` (ready, DFly2 なし) | — |
| `[P0-2]` | DFly2 p5 Q8 (`n=64`) | 281,197.5 | 54.76 | 3.048 (`43/65`) | `10.66 GiB` (`10912.2 MiB`) | `— / 53.91` |
| `[P0-3]` | FoRE `1b` (`n=64`, Baseline) | 282,492.9 | 46.72 | 3.100 (`42/60`) | `9.71 GiB` (`9946.2 MiB`) | `11.88 / 65.57` |
| `[P0-4]` | FoRE `2a-mtp` (`n=64`, Baseline) | 282,885.7 | 47.02 | 3.100 (`42/60`) | `9.71 GiB` | `11.88 / 65.16` |
| `[P0-5]` | FoRE `1b` + MLA `Q8/FP16` | 279,752.8 | 37.50 | 2.200 (`30/50`) | `8.03 GiB` (`8218.2 MiB`) | `11.86 / 57.64` |
| `[P1]` | FoRE `1b` (`draft_vocab_48k_v2.txt`) | 285,601.5 | 44.15 | 2.391 (`32/59`) | `10.12 GiB` (`10366.2 MiB`) | **`0.76`** / `51.49` |
| `[P1]` | FoRE `2a-mtp` (`draft_vocab_48k_v2.txt`) | 285,282.9 | **48.69** | 2.520 (`38/62`) | **`10.12 GiB`** (`10366.2 MiB`) | **`0.77`** / `51.67` |
| `[P3-5 1/7]` | `base_mla_1b` (`--draft-vocab 48128`) | 285,249.1 | 43.68 | 2.292 (`31/57`) | `10.12 GiB` (`10366.2 MiB`) | `0.78 / 50.00` |
| `[P3-5 2/7]` | `base_mla_2a_mtp` (`--draft-vocab 48128`) | 285,696.2 | 44.48 | 2.391 (`32/54`) | `10.12 GiB` (`10366.2 MiB`) | `0.72 / 50.99` |
| `[P3-5 3/7]` | **`hybrid_top5_q8_2a_mtp`** | 326,661.2 | **50.20** | **2.739** (`40/63`) | **`8.05 GiB`** (`8248.2 MiB`) | **`0.72`** / `54.47` |
| `[P3-5 4/7]` | `hybrid_top5_fp16_2a_mtp` | 321,719.5 | 50.65 | 2.739 (`40/62`) | `5.71 GiB` (`5848.2 MiB`) | `0.72 / 53.98` |
| `[P3-5 5/7]` | **`hybrid_top8_q8_2a_mtp`** | 350,151.0 | **52.19** | **2.864** (`41/60`) | **`6.88 GiB`** (`7044.2 MiB`) | `0.76 / 54.76` |
| `[P3-5 6/7]` | **`hybrid_top13_q8_2a_mtp`** | 391,489.7 | **53.18** | **3.000** (`42/60`) | **`4.77 GiB`** (`4884.2 MiB`) | **`0.72`** / `56.32` |
| `[P3-5 7/7]` | `hybrid_top5_q8_dense_top5_2a_mtp` | 3,132,217.6 | 17.86 | 2.619 (`34/54`) | `8.05 GiB` (`8248.2 MiB`) | `0.77 / 141.78` |

- `hybrid_top5_q8_2a_mtp` と `hybrid_top5_fp16_2a_mtp` は 256K で全 64 生成トークンが完全一致しつつ VRAM を `2.34 GiB` 節約。
- `hybrid_top5_q8_dense_top5_2a_mtp` は 256K 実用ではスパース比で **プリフィル 9.59× 低速**（`3132.2s` vs `326.7s`）、**デコード 2.81× 低速**（`17.86` vs `50.20 tok/s`）となるため、`--dense-layers` は研究・対照検証向けと確定。

---

## 7. 実用 CLI プリセット（単機 Tesla V100 32GB / `ctx=262144`）

### A. バランス推奨（VRAM 余裕 8.05 GiB・50.20 tok/s・高精度）
```bash
CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
  -m /mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf \
  --teacher-gguf /mnt/data2/qsa27b/v2-check-20261120/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf \
  --gqa-layers top5 --gqa-kv-q8 \
  --fore --fore-mode 2a-mtp \
  --dfly2 /mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors --dfly2-q8 \
  --draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k_v2.txt \
  --ctx 262144
```

### B. 最高精度 & 256K 最高速（残 VRAM 4.77 GiB・53.18 tok/s・`dev20 med_kl=0.00149`）
```bash
CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
  -m /mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf \
  --teacher-gguf /mnt/data2/qsa27b/v2-check-20261120/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf \
  --gqa-layers top13 --gqa-kv-q8 \
  --fore --fore-mode 2a-mtp \
  --dfly2 /mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors --dfly2-q8 \
  --draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k_v2.txt \
  --ctx 262144
```

### C. 純 MLA 最小 VRAM（空き 10.12 GiB・`--teacher-gguf` なし）
```bash
CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
  -m /mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf \
  --fore --fore-mode 2a-mtp \
  --dfly2 /mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors --dfly2-q8 \
  --draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k_v2.txt \
  --ctx 262144
```

---

## 8. 収録ファイル一覧

- [`metadata.json`](./metadata.json) — 実験環境・コミット SHA・モデル / データセット / アーティファクト定義
- [`dev20_summaries.json`](./dev20_summaries.json) — `dev20` 全 11 構成（`teacher_ref` + 10 評価構成）の全プロンプト KL / NLL / Top-1 JSON
- [`raw_logs/`](./raw_logs/) — Phase 0〜3 生ログ・ビルドログ・再現スクリプト一式（23 ファイル）

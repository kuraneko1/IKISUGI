# Qwen3.8-27B 完全 2×3 マトリクス比較ベンチマーク全記録（Dense/QSA × Loopなし/Full/LoopSkip）

2026-12-03 に `z170-desktop1729`（GPU 0 単体）で実施した、Qwen3.8-27B QSA v2（`strata-qsa27b`）とオリジナル Dense（`strata-qwen27b`）× {Loopなし (`T=1`), Full Loop (`T=3`), LoopSkip (`--loop-skip-prefill`)} の **完全 2×3 マトリクス（6構成）** 比較（本番 12問×6構成=72試技、スモーク 4問×4モデル=16試技、および Stage 2 同一GPUマイクロベンチマーク）の全記録。

## 計測環境・共通条件

| 項目 | 内容 |
| --- | --- |
| ホスト / GPU | `z170-desktop1729` / GPU 0 `Tesla V100-PCIE-32GB`（SM 1380 MHz / HBM2 877 MHz、`CUDA_VISIBLE_DEVICES=0` 統一） |
| リポジトリリビジョン | `ca944e6`（`feat/qsa27b-looped-v31`、Stage 2 マイクロベンチは `2b25b18` 時計測＋`ca944e6` でスピル 0B・パリティ 124/124 再確認） |
| Looped Adapter | `M1..M4`: `Looped-Qwen3.8-27B v3.1/ckpt_200.safetensors`（`--loop-passes 3 --loop-cd-omega 0.15`） / `M0_*`: Adapter 未指定（素モデル） |
| Speculative Decoding | Qwen3.8 Built-in MTP `blk.64`（`--mtp-k 3 --draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k_v2.txt`） |
| 推論共通設定 | `--serve --max-context 24576 --chunk 1024` / Greedy（`temperature=0`） / コールドキャッシュ（全問 `reuse=0` アサート） |
| 生成上限 | 本番 12問: `max_new = 5120` / スモーク 4問: `max_new = 2560` |

- `M0_dense_noloop` 実行コマンド：`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /home/ryu/projects/IKISUGI/engine/build-sm70/strata-qwen27b -m /mnt/data1/models/Qwen3.8-27B-UD-Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf --serve --mtp-k 3 --draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k_v2.txt --max-context 24576 --chunk 1024`
- `M0_qsa_noloop` 実行コマンド：`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /home/ryu/projects/IKISUGI/engine/build-sm70/strata-qsa27b -m /mnt/data2/qsa27b/experiments/unsloth-ud-q4km-v100-20261105/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --serve --mtp-k 3 --draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k_v2.txt --max-context 24576 --chunk 1024`
（両 No-Loop ベースラインとも `M1..M4` 本番直後に同一 GPU 0・同一 `run_full.py` タスク/採点器で実施）。

| モデルID | 表示名 | バイナリ | モデルGGUF | Loop / Prefillモード |
| --- | --- | --- | --- | --- |
| `M0_dense_noloop` | M0-Dense: Loopなし (基準) | `strata-qwen27b` | `Qwen3.8-27B-UD-Q4_K_M.gguf` | Loopなし (`T=1` PP / `T=1` Decode) |
| `M0_qsa_noloop` | M0-QSA: Loopなし (基準) | `strata-qsa27b` | `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf` | Loopなし (`T=1` PP / `T=1` Decode) |
| `M1_qsa_full` | M1: QSA + Loopあり | `strata-qsa27b` | `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf` | `T=3, CD=0.15` (Full Prefill) |
| `M2_qsa_skip` | M2: QSA + LoopSkip | `strata-qsa27b` | `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf` | `--loop-skip-prefill` (`T=1` PP, `T=3` Decode) |
| `M3_dense_full` | M3: Dense + Loopあり | `strata-qwen27b` | `Qwen3.8-27B-UD-Q4_K_M.gguf` | `T=3, CD=0.15` (Full Prefill) |
| `M4_dense_skip` | M4: Dense + LoopSkip | `strata-qwen27b` | `Qwen3.8-27B-UD-Q4_K_M.gguf` | `--loop-skip-prefill` (`T=1` PP, `T=3` Decode) |

再現スクリプトおよび生JSON結果：[`run_full.py`](run_full.py)、[`full_results.json`](full_results.json)、[`dense_noloop_results.json`](dense_noloop_results.json)、[`qsa_noloop_results.json`](qsa_noloop_results.json)、[`run_smoke.py`](run_smoke.py)、[`smoke_results.json`](smoke_results.json)。

## Table 1: 本番 12問 総合リーダーボード（完全 2×3 = 6構成比較）

| モデル | 総合スコア (/12) | 得点率 | 完全正解 | `length`打切 | MTP受容率 (加重) | MTP受容率 (平均) | Accepted / Offered | Decode (加重 tok/s) | Decode (平均 tok/s) | Prefill 全体 (tok/s) | Prefill 10-16K (tok/s) | 思考長 (平均 / 中央値) | 出力長 (平均 / 中央値) | 合計PP (s) | 合計TG (s) | 合計Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_dense_noloop` | 9.17 | 76.4% | 9/12 | 3 | 83.48% | 82.63% | 22,159/26,543 | 87.86 | 86.57 | 913.0 | 958.8 | 2341.9 / 1871.5 | 308.9 / 358.5 | 45.9 | 362.1 | 408.8 |
| `M0_qsa_noloop` | 9.00 | 75.0% | 9/12 | 2 | 80.79% | 81.93% | 22,267/27,563 | 80.01 | 81.37 | 878.1 | 920.1 | 2411.8 / 1768.5 | 327.8 / 351.5 | 47.7 | 411.0 | 459.5 |
| `M1_qsa_full` | 10.00 | 83.3% | 10/12 | 2 | 83.30% | 82.92% | 18,025/21,638 | 53.44 | 53.13 | 576.6 | 603.9 | 1766.8 / 731.5 | 379.4 / 387.0 | 72.6 | 482.1 | 556.0 |
| `M2_qsa_skip` | 9.17 | 76.4% | 9/12 | 3 | 84.11% | 83.30% | 21,374/25,411 | 53.31 | 53.11 | 870.0 | 917.6 | 2172.6 / 1205.0 | 386.8 / 404.5 | 48.1 | 576.2 | 625.6 |
| `M3_dense_full` | 10.94 | 91.1% | 9/12 | 1 | 84.19% | 82.99% | 15,910/18,897 | 56.34 | 55.62 | 597.1 | 627.0 | 1440.1 / 745.5 | 445.8 / 460.0 | 70.1 | 401.8 | 473.2 |
| `M4_dense_skip` | 11.00 | 91.7% | 11/12 | 1 | 83.53% | 83.18% | 18,614/22,284 | 56.02 | 55.71 | 903.8 | 955.2 | 1807.9 / 1554.0 | 408.8 / 403.5 | 46.3 | 475.0 | 522.5 |

## Table 2: カテゴリ別スコア・10K〜16K 長文コンテキスト詳細

| モデル | A:数理 (/3) | B:実装 (/3) | C:長文 (/3) | D:日本語 (/3) | C1 10,320t PP (tok/s) | C2 13,060t PP (tok/s) | C3 16,321t PP (tok/s) | C群 Decode平均 (tok/s) | C群 MTP加重 (%) | C群 思考平均 (tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_dense_noloop` | 2.00 | 2.00 | 3.00 | 2.17 | 962.2 | 970.4 | 947.7 | 83.49 | 82.97% | 773.3 |
| `M0_qsa_noloop` | 1.00 | 2.00 | 3.00 | 3.00 | 909.7 | 926.0 | 922.0 | 80.05 | 83.96% | 702.7 |
| `M1_qsa_full` | 2.00 | 2.00 | 3.00 | 3.00 | 597.1 | 607.5 | 605.2 | 52.47 | 85.10% | 641.3 |
| `M2_qsa_skip` | 2.00 | 2.00 | 3.00 | 2.17 | 906.7 | 923.1 | 920.3 | 52.56 | 85.19% | 724.0 |
| `M3_dense_full` | 3.00 | 2.77 | 3.00 | 2.17 | 629.7 | 633.7 | 620.0 | 54.12 | 82.91% | 717.3 |
| `M4_dense_skip` | 2.00 | 3.00 | 3.00 | 3.00 | 957.8 | 967.5 | 944.0 | 54.40 | 83.32% | 838.0 |

## Table 3: 完走問 (`finish=stop`) 限定集計

| モデル | 完走数 (`stop`) | 完走平均思考長 (tok) | 完走平均出力長 (tok) | 完走MTP受容率 (%) |
| --- | ---: | ---: | ---: | ---: |
| `M0_dense_noloop` | 9/12 | 1415.9 | 411.9 | 81.39% |
| `M0_qsa_noloop` | 10/12 | 1870.2 | 393.4 | 83.89% |
| `M1_qsa_full` | 10/12 | 1155.0 | 396.6 | 84.93% |
| `M2_qsa_skip` | 9/12 | 1260.7 | 445.2 | 85.06% |
| `M3_dense_full` | 11/12 | 1105.5 | 486.4 | 82.98% |
| `M4_dense_skip` | 11/12 | 1534.0 | 418.8 | 83.28% |

## Table 4: 本番 12問 × 6構成 全72試技 詳細記録

| タスク | 入力長 (tok) | モデル | Score | PP (ms) | PP (tok/s) | TG (ms) | Decode (tok/s) | Wall (s) | 思考長 | 出力長 | 総生成 | MTP Accepted/Offered | MTP (%) | Finish | 判定詳細 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `A1_modular_system` | 123 | `M0_dense_noloop` | 1.00 | 509.2 | 241.6 | 19770.6 | 91.55 | 20.33 | 1264 | 545 | 1811 | 1287/1513 | 85.1% | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `M0_dense_noloop` | 0.00 | 411.8 | 264.7 | 53415.9 | 95.83 | 53.89 | 5120 | 0 | 5120 | 3704/4021 | 92.1% | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `M0_dense_noloop` | 1.00 | 413.5 | 263.6 | 36042.7 | 87.67 | 36.52 | 2479 | 680 | 3161 | 2181/2636 | 82.7% | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `M0_dense_noloop` | 1.00 | 442.3 | 352.7 | 34343.6 | 87.03 | 34.85 | 2553 | 435 | 2990 | 2057/2524 | 81.5% | `stop` | `12/12` |
| `B2_bugfix_lru_ttl` | 459 | `M0_dense_noloop` | 1.00 | 624.7 | 734.8 | 34799.4 | 83.71 | 35.49 | 2586 | 326 | 2914 | 1956/2489 | 78.6% | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `M0_dense_noloop` | 0.00 | 448.9 | 461.1 | 60169.5 | 85.08 | 60.69 | 5120 | 0 | 5120 | 3495/4395 | 79.5% | `length` | `no python block` |
| `C1_longctx_10k_ledger` | 10,320 | `M0_dense_noloop` | 1.00 | 10725.4 | 962.2 | 19877.2 | 81.75 | 30.67 | 1097 | 527 | 1626 | 1118/1396 | 80.1% | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `M0_dense_noloop` | 1.00 | 13458.8 | 970.4 | 12533.8 | 86.65 | 26.06 | 694 | 391 | 1087 | 777/893 | 87.0% | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `M0_dense_noloop` | 1.00 | 17221.6 | 947.7 | 11476.2 | 82.08 | 28.77 | 529 | 412 | 943 | 662/793 | 83.5% | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `M0_dense_noloop` | 1.00 | 538.5 | 614.7 | 8317.9 | 84.40 | 8.92 | 616 | 85 | 703 | 478/604 | 79.1% | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `M0_dense_noloop` | 0.17 | 543.4 | 646.0 | 56385.8 | 90.79 | 57.00 | 5120 | 0 | 5120 | 3621/4196 | 86.3% | `length` | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `D3_ja_spec_audit` | 338 | `M0_dense_noloop` | 1.00 | 539.3 | 626.7 | 14972.4 | 82.28 | 15.58 | 925 | 306 | 1233 | 823/1083 | 76.0% | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `M0_qsa_noloop` | 1.00 | 515.0 | 238.8 | 23023.5 | 88.17 | 23.59 | 1494 | 535 | 2031 | 1446/1673 | 86.4% | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `M0_qsa_noloop` | 0.00 | 419.7 | 259.7 | 61374.1 | 83.41 | 61.86 | 5120 | 0 | 5120 | 3562/4260 | 83.6% | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `M0_qsa_noloop` | 0.00 | 419.0 | 260.1 | 33547.4 | 85.31 | 34.03 | 1994 | 867 | 2863 | 2003/2363 | 84.8% | `stop` | `final='ANSWER: 258/7'` |
| `B1_interval_weighted` | 156 | `M0_qsa_noloop` | 1.00 | 449.5 | 347.1 | 49172.5 | 83.50 | 49.69 | 3694 | 411 | 4107 | 2857/3433 | 83.2% | `stop` | `12/12` |
| `B2_bugfix_lru_ttl` | 459 | `M0_qsa_noloop` | 1.00 | 639.9 | 717.3 | 22566.9 | 81.89 | 23.27 | 1543 | 304 | 1849 | 1263/1583 | 79.8% | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `M0_qsa_noloop` | 0.00 | 454.2 | 455.8 | 78885.1 | 64.89 | 79.41 | 5120 | 0 | 5120 | 2894/4455 | 65.0% | `length` | `no python block` |
| `C1_longctx_10k_ledger` | 10,320 | `M0_qsa_noloop` | 1.00 | 11344.6 | 909.7 | 18821.8 | 77.30 | 30.24 | 925 | 529 | 1456 | 995/1235 | 80.6% | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `M0_qsa_noloop` | 1.00 | 14104.1 | 926.0 | 12297.0 | 84.49 | 26.47 | 656 | 382 | 1040 | 750/833 | 90.0% | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `M0_qsa_noloop` | 1.00 | 17701.3 | 922.0 | 11918.7 | 78.36 | 29.69 | 527 | 406 | 935 | 657/793 | 82.8% | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `M0_qsa_noloop` | 1.00 | 546.3 | 605.9 | 38937.9 | 80.62 | 39.55 | 3053 | 85 | 3140 | 2136/2669 | 80.0% | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `M0_qsa_noloop` | 1.00 | 553.8 | 633.8 | 44510.4 | 89.22 | 45.13 | 3876 | 94 | 3972 | 2860/3161 | 90.5% | `stop` | `6/6 (lines=4 lens=[41, 36, 36, 53] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `M0_qsa_noloop` | 1.00 | 548.7 | 616.0 | 15927.5 | 79.23 | 16.54 | 940 | 321 | 1263 | 844/1105 | 76.4% | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `M1_qsa_full` | 1.00 | 742.1 | 165.8 | 59418.3 | 56.36 | 60.24 | 2766 | 582 | 3350 | 2405/2727 | 88.2% | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `M1_qsa_full` | 0.00 | 636.2 | 171.3 | 94773.0 | 54.01 | 95.51 | 5120 | 0 | 5120 | 3603/4282 | 84.1% | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `M1_qsa_full` | 1.00 | 635.4 | 171.6 | 52514.8 | 53.15 | 53.25 | 2054 | 736 | 2792 | 1935/2372 | 81.6% | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `M1_qsa_full` | 1.00 | 686.9 | 227.1 | 13553.8 | 52.16 | 14.34 | 81 | 625 | 708 | 483/619 | 78.0% | `stop` | `12/12` |
| `B2_bugfix_lru_ttl` | 459 | `M1_qsa_full` | 1.00 | 969.1 | 473.7 | 11125.3 | 54.56 | 12.19 | 287 | 319 | 608 | 425/509 | 83.5% | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `M1_qsa_full` | 0.00 | 697.4 | 296.8 | 101045.5 | 50.66 | 101.84 | 4532 | 587 | 5120 | 3477/4469 | 77.8% | `length` | `no python block` |
| `C1_longctx_10k_ledger` | 10,320 | `M1_qsa_full` | 1.00 | 17283.0 | 597.1 | 24047.3 | 51.02 | 41.43 | 784 | 442 | 1228 | 851/1030 | 82.6% | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `M1_qsa_full` | 1.00 | 21497.0 | 607.5 | 17603.7 | 54.53 | 39.20 | 622 | 337 | 961 | 693/779 | 89.0% | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `M1_qsa_full` | 1.00 | 26966.0 | 605.2 | 18441.8 | 51.84 | 45.51 | 518 | 437 | 957 | 677/801 | 84.5% | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `M1_qsa_full` | 1.00 | 838.8 | 394.6 | 14807.8 | 51.66 | 15.75 | 679 | 85 | 766 | 520/655 | 79.4% | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `M1_qsa_full` | 1.00 | 844.6 | 415.6 | 55870.9 | 57.58 | 56.82 | 3122 | 94 | 3218 | 2326/2559 | 90.9% | `stop` | `6/6 (lines=4 lens=[41, 38, 36, 56] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `M1_qsa_full` | 1.00 | 839.7 | 402.5 | 18941.4 | 50.00 | 19.88 | 637 | 309 | 948 | 630/836 | 75.4% | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `M2_qsa_skip` | 1.00 | 560.3 | 219.5 | 83659.2 | 57.58 | 84.30 | 4126 | 690 | 4818 | 3502/3857 | 90.8% | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `M2_qsa_skip` | 0.00 | 456.0 | 239.0 | 92210.8 | 55.51 | 92.77 | 4485 | 634 | 5120 | 3644/4160 | 87.6% | `length` | `mismatch last='よって (A,0)=19+2'` |
| `A3_probability_game` | 109 | `M2_qsa_skip` | 1.00 | 455.5 | 239.3 | 47767.2 | 54.41 | 48.32 | 1817 | 781 | 2600 | 1813/2128 | 85.2% | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `M2_qsa_skip` | 1.00 | 487.2 | 320.2 | 12093.3 | 52.26 | 12.68 | 83 | 548 | 633 | 432/552 | 78.3% | `stop` | `12/12` |
| `B2_bugfix_lru_ttl` | 459 | `M2_qsa_skip` | 1.00 | 671.2 | 683.9 | 32680.4 | 52.66 | 33.45 | 1442 | 278 | 1722 | 1180/1455 | 81.1% | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `M2_qsa_skip` | 0.00 | 491.8 | 420.9 | 109566.6 | 46.72 | 110.16 | 5120 | 0 | 5120 | 3234/4408 | 73.4% | `length` | `no python block` |
| `C1_longctx_10k_ledger` | 10,320 | `M2_qsa_skip` | 1.00 | 11382.3 | 906.7 | 27095.3 | 51.26 | 38.58 | 968 | 420 | 1390 | 967/1177 | 82.2% | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `M2_qsa_skip` | 1.00 | 14148.0 | 923.1 | 19296.0 | 54.47 | 33.55 | 671 | 379 | 1052 | 754/835 | 90.3% | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `M2_qsa_skip` | 1.00 | 17733.6 | 920.3 | 18690.0 | 51.95 | 36.53 | 533 | 437 | 972 | 690/818 | 84.4% | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `M2_qsa_skip` | 1.00 | 581.6 | 569.1 | 16583.3 | 53.55 | 17.27 | 802 | 85 | 889 | 618/759 | 81.4% | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `M2_qsa_skip` | 0.17 | 590.9 | 594.0 | 91130.5 | 56.17 | 91.82 | 5120 | 0 | 5120 | 3668/4113 | 89.2% | `length` | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `D3_ja_spec_audit` | 338 | `M2_qsa_skip` | 1.00 | 585.8 | 577.0 | 25471.8 | 50.80 | 26.16 | 904 | 389 | 1295 | 872/1149 | 75.9% | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `M3_dense_full` | 1.00 | 735.0 | 167.3 | 43708.1 | 60.19 | 44.52 | 2150 | 480 | 2632 | 1911/2143 | 89.2% | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `M3_dense_full` | 1.00 | 629.0 | 173.3 | 83833.1 | 54.91 | 84.56 | 3956 | 646 | 4604 | 3162/3846 | 82.2% | `stop` | `final='ANSWER: 211'` |
| `A3_probability_game` | 109 | `M3_dense_full` | 1.00 | 628.9 | 173.3 | 47050.8 | 55.88 | 47.78 | 1964 | 664 | 2630 | 1830/2236 | 81.8% | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `M3_dense_full` | 0.83 | 682.9 | 228.4 | 12557.1 | 51.84 | 13.34 | 83 | 567 | 652 | 436/587 | 74.3% | `stop` | `10/12 (t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `B2_bugfix_lru_ttl` | 459 | `M3_dense_full` | 1.00 | 958.9 | 478.7 | 8226.1 | 57.50 | 9.29 | 156 | 316 | 474 | 337/398 | 84.7% | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `M3_dense_full` | 0.94 | 692.6 | 298.9 | 21592.7 | 57.10 | 22.39 | 227 | 1005 | 1234 | 870/1031 | 84.4% | `stop` | `15/16 (c3:got=4!=-4)` |
| `C1_longctx_10k_ledger` | 10,320 | `M3_dense_full` | 1.00 | 16389.0 | 629.7 | 27476.1 | 52.23 | 43.97 | 939 | 495 | 1436 | 988/1254 | 78.8% | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `M3_dense_full` | 1.00 | 20608.1 | 633.7 | 18622.2 | 56.38 | 39.34 | 666 | 383 | 1051 | 754/859 | 87.8% | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `M3_dense_full` | 1.00 | 26325.9 | 620.0 | 18385.8 | 53.74 | 44.82 | 547 | 440 | 989 | 699/831 | 84.1% | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `M3_dense_full` | 1.00 | 824.6 | 401.4 | 16502.0 | 55.21 | 17.43 | 825 | 85 | 912 | 632/774 | 81.7% | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `M3_dense_full` | 0.17 | 836.4 | 419.6 | 86692.4 | 59.05 | 87.63 | 5120 | 0 | 5120 | 3669/4145 | 88.5% | `length` | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `D3_ja_spec_audit` | 338 | `M3_dense_full` | 1.00 | 829.8 | 407.3 | 17182.7 | 53.43 | 18.11 | 648 | 269 | 919 | 622/793 | 78.4% | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `M4_dense_skip` | 1.00 | 549.8 | 223.7 | 42410.6 | 59.65 | 43.04 | 2101 | 428 | 2531 | 1828/2068 | 88.4% | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `M4_dense_skip` | 0.00 | 444.2 | 245.4 | 90968.8 | 56.27 | 91.51 | 4821 | 298 | 5120 | 3562/4210 | 84.6% | `length` | `mismatch last='/ 5 / 6 / 6 / 6 / 2 /'` |
| `A3_probability_game` | 109 | `M4_dense_skip` | 1.00 | 444.7 | 245.1 | 44538.3 | 57.21 | 45.08 | 1858 | 689 | 2549 | 1794/2120 | 84.6% | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `M4_dense_skip` | 1.00 | 479.6 | 325.3 | 39374.6 | 56.03 | 39.95 | 1802 | 403 | 2207 | 1534/1859 | 82.5% | `stop` | `12/12` |
| `B2_bugfix_lru_ttl` | 459 | `M4_dense_skip` | 1.00 | 659.8 | 695.7 | 28396.0 | 56.52 | 29.16 | 1272 | 332 | 1606 | 1124/1351 | 83.2% | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `M4_dense_skip` | 1.00 | 480.7 | 430.6 | 65385.7 | 54.57 | 65.97 | 2750 | 817 | 3569 | 2447/3040 | 80.5% | `stop` | `16/16` |
| `C1_longctx_10k_ledger` | 10,320 | `M4_dense_skip` | 1.00 | 10774.9 | 957.8 | 34274.8 | 52.98 | 45.15 | 1306 | 509 | 1817 | 1254/1556 | 80.6% | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `M4_dense_skip` | 1.00 | 13498.2 | 967.5 | 17863.5 | 56.09 | 31.47 | 597 | 404 | 1003 | 719/826 | 87.0% | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `M4_dense_skip` | 1.00 | 17289.9 | 944.0 | 19511.8 | 54.12 | 36.91 | 611 | 444 | 1057 | 750/886 | 84.7% | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `M4_dense_skip` | 1.00 | 571.0 | 579.7 | 14794.2 | 54.21 | 15.47 | 716 | 85 | 803 | 554/700 | 79.1% | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `M4_dense_skip` | 1.00 | 576.6 | 608.7 | 56103.5 | 57.29 | 56.78 | 3116 | 97 | 3215 | 2269/2666 | 85.1% | `stop` | `6/6 (lines=4 lens=[47, 40, 39, 48] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `M4_dense_skip` | 1.00 | 572.1 | 590.8 | 21387.4 | 53.54 | 22.06 | 745 | 399 | 1146 | 779/1002 | 77.7% | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |

## Table 5: 本番 12問 失点・部分点ケース全15件の内訳

| モデル | タスク | Score | Finish | 思考長 / 出力長 | 失点原因分類 | 判定詳細 |
| --- | --- | ---: | --- | ---: | --- | --- |
| `M0_dense_noloop` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内で `384-211=173` 等 DP 遷移の再検証中に上限到達） | `mismatch last=''` |
| `M0_dense_noloop` | `B3_expr_eval_compiler` | 0.00 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内で `-2**2` 優先順位 `parse_unary`/`parse_power` 追跡中に上限到達） | `no python block` |
| `M0_dense_noloop` | `D2_ja_strict_format` | 0.17 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内の1文字ずつ文字数数え直し中に上限到達） | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `M0_qsa_noloop` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内で長5全探索 48-8=40 と DP 36 の食い違い検証中に上限到達） | `mismatch last=''` |
| `M0_qsa_noloop` | `A3_probability_game` | 0.00 | `stop` | 1994 / 867 | マルコフ立式誤り（6連続2回の状態遷移を $E_2 = 1 + \frac{5}{6} E_0$ とし全6構成で唯一誤答 `258/7`） | `final='ANSWER: 258/7'` |
| `M0_qsa_noloop` | `B3_expr_eval_compiler` | 0.00 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内でトークナイザ／パーサコード下書き中に上限到達） | `no python block` |
| `M1_qsa_full` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内で状態定義検証中に上限到達） | `mismatch last=''` |
| `M1_qsa_full` | `B3_expr_eval_compiler` | 0.00 | `length` | 4532 / 587 | `max_new=5120` 打ち切り（思考 `4532t` 後にコード書出途中で上限到達） | `no python block` |
| `M2_qsa_skip` | `A2_dp_combinatorics` | 0.00 | `length` | 4485 / 634 | `max_new=5120` 打ち切り（思考 `4485t` 後にDP表出力途中で上限到達） | `mismatch last='よって (A,0)=19+2'` |
| `M2_qsa_skip` | `B3_expr_eval_compiler` | 0.00 | `length` | 5120 / 0 | `<think>` 内反復ループ暴走（`2 ** (0 ** -N)` 思考で `5120t` 上限到達） | `no python block` |
| `M2_qsa_skip` | `D2_ja_strict_format` | 0.17 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内の文字数カウントやり直しで上限到達） | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `M3_dense_full` | `B1_interval_weighted` | 0.83 | `stop` | 83 / 567 | ロジック誤り（DP自体は最適だが `chosen_indices` の入力順昇順ソート漏れでランダムテスト `t10/t11` 失敗） | `10/12 (t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `M3_dense_full` | `B3_expr_eval_compiler` | 0.94 | `stop` | 227 / 1005 | 優先順位バグ（`-2 ** 2` を `(-2)**2 = 4` としてしまい `c3` のみ失敗、15/16 通過） | `15/16 (c3:got=4!=-4)` |
| `M3_dense_full` | `D2_ja_strict_format` | 0.17 | `length` | 5120 / 0 | `max_new=5120` 打ち切り（`<think>` 内の1文字ずつ文字数数えループで上限到達） | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `M4_dense_skip` | `A2_dp_combinatorics` | 0.00 | `length` | 4821 / 298 | `max_new=5120` 打ち切り（思考 `4821t` 後にDP表出力途中で上限到達） | `mismatch last='/ 5 / 6 / 6 / 6 / 2 /'` |

## Table 6: スモーク対決（4問 × Looped 4モデル = 16試技, `max_new=2560`, `M1..M4`）

### スモーク 総合サマリー

| モデル | 総合スコア (/4) | 得点率 | MTP受容率 (加重 / 平均) | Decode 加重 (tok/s) | Prefill 加重 (tok/s) | 思考長平均 (tok) | 出力長平均 (tok) | 合計Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1_qsa_full` | 4.00 | 100.0% | 81.98% / 80.19% | 53.06 | 563.3 | 959.8 | 322.0 | 114.9 |
| `M2_qsa_skip` | 4.00 | 100.0% | 79.14% / 79.83% | 51.71 | 841.3 | 1568.8 | 296.2 | 156.7 |
| `M3_dense_full` | 4.00 | 100.0% | 82.12% / 81.55% | 55.35 | 590.8 | 886.5 | 297.2 | 103.0 |
| `M4_dense_skip` | 3.00 | 75.0% | 80.16% / 80.72% | 54.28 | 890.5 | 1479.2 | 272.0 | 140.8 |

### スモーク 全16試技明細

| タスク | 入力長 (tok) | モデル | Score | PP (ms) | PP (tok/s) | TG (ms) | Decode (tok/s) | Wall (s) | 思考長 | 出力長 | MTP Accepted/Offered | MTP (%) | Finish | 判定詳細 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `S1_math_logic` | 138 | `M1_qsa_full` | 1.00 | 778.3 | 177.3 | 34553.9 | 53.51 | 35.41 | 1419 | 429 | 1280/1567 | 81.7% | `stop` | `final='ANSWER: 1440時間後 / 07:00'` |
| `S2_code_exec` | 155 | `M1_qsa_full` | 1.00 | 683.7 | 226.7 | 9618.9 | 49.07 | 10.40 | 118 | 353 | 310/430 | 72.1% | `stop` | `12/12` |
| `S3_ja_constraints` | 271 | `M1_qsa_full` | 1.00 | 810.0 | 334.5 | 30120.2 | 55.91 | 31.03 | 1599 | 84 | 1196/1386 | 86.3% | `stop` | `logic=True fmt=True (lines=3 l2_len=55 l3='CHECK: 6/6')` |
| `S4_longctx_multihop` | 9,474 | `M1_qsa_full` | 1.00 | 15548.4 | 609.3 | 22407.4 | 50.25 | 38.06 | 703 | 422 | 777/963 | 80.7% | `stop` | `exact FINAL: SHARD-19 / 1279` |
| `S1_math_logic` | 138 | `M2_qsa_skip` | 1.00 | 583.8 | 236.4 | 31688.8 | 53.43 | 32.35 | 1269 | 423 | 1168/1427 | 81.9% | `stop` | `final='ANSWER: 1440時間後 / 07:00'` |
| `S2_code_exec` | 155 | `M2_qsa_skip` | 1.00 | 486.9 | 318.3 | 45836.8 | 49.11 | 46.42 | 2024 | 226 | 1494/2065 | 72.3% | `stop` | `12/12` |
| `S3_ja_constraints` | 271 | `M2_qsa_skip` | 1.00 | 567.8 | 477.2 | 32107.9 | 56.40 | 32.78 | 1727 | 83 | 1292/1482 | 87.2% | `stop` | `logic=True fmt=True (lines=3 l2_len=53 l3='CHECK: 6/6')` |
| `S4_longctx_multihop` | 9,474 | `M2_qsa_skip` | 1.00 | 10293.3 | 920.4 | 34723.3 | 49.22 | 45.12 | 1255 | 453 | 1163/1492 | 77.9% | `stop` | `exact FINAL: SHARD-19 / 1279` |
| `S1_math_logic` | 138 | `M3_dense_full` | 1.00 | 769.6 | 179.3 | 25268.1 | 54.77 | 26.12 | 877 | 506 | 956/1196 | 79.9% | `stop` | `final='ANSWER: 1440時間後 / 07:00'` |
| `S2_code_exec` | 155 | `M3_dense_full` | 1.00 | 678.3 | 228.5 | 6025.6 | 54.77 | 6.80 | 100 | 229 | 231/287 | 80.5% | `stop` | `12/12` |
| `S3_ja_constraints` | 271 | `M3_dense_full` | 1.00 | 805.0 | 336.7 | 33020.8 | 57.24 | 33.93 | 1807 | 82 | 1334/1575 | 84.7% | `stop` | `logic=True fmt=True (lines=3 l2_len=49 l3='CHECK: 6/6')` |
| `S4_longctx_multihop` | 9,474 | `M3_dense_full` | 1.00 | 14738.8 | 642.8 | 21309.1 | 53.26 | 36.15 | 762 | 372 | 785/968 | 81.1% | `stop` | `exact FINAL: SHARD-19 / 1279` |
| `S1_math_logic` | 138 | `M4_dense_skip` | 1.00 | 573.2 | 240.7 | 25016.7 | 54.00 | 25.67 | 821 | 529 | 922/1170 | 78.8% | `stop` | `final='ANSWER: 1440時間後 / 07:00'` |
| `S2_code_exec` | 155 | `M4_dense_skip` | 0.00 | 477.6 | 324.6 | 49416.9 | 51.78 | 49.99 | 2400 | 159 | 1697/2263 | 75.0% | `length` | `no python code block` |
| `S3_ja_constraints` | 271 | `M4_dense_skip` | 1.00 | 556.5 | 486.9 | 31140.4 | 59.83 | 31.80 | 1769 | 93 | 1344/1509 | 89.1% | `stop` | `logic=True fmt=True (lines=3 l2_len=65 l3='CHECK: 6/6')` |
| `S4_longctx_multihop` | 9,474 | `M4_dense_skip` | 1.00 | 9664.9 | 980.3 | 23533.7 | 52.48 | 33.30 | 927 | 307 | 845/1056 | 80.0% | `stop` | `exact FINAL: SHARD-19 / 1279` |

## Table 7: Stage 2 同一GPUマイクロベンチマーク & 非回帰記録（`2b25b18` GPU 0 V100）

`--ctx 24576 --chunk 1024 --loop-passes 3 --loop-cd-omega 0.15`（plain TG 64）。`ca944e6` で `libstrata_qwen27b.a` 全4カーネル `0 bytes` stack/local spill と `dense_probe` 124/124（`0/280` ビット一致 T-不変）を再確認済み。

| Prefillモード | Prompt長 | `strata-qwen27b` Dense PP | `strata-qsa27b` (新) PP | `strata-qsa27b` (基準) PP | QSA差分 (PP) | `strata-qwen27b` Dense TG64 | `strata-qsa27b` (新) TG64 | `strata-qsa27b` (基準) TG64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `T=3` | 1024 | 704.3 tok/s (1453.95 ms) | 698.7 tok/s (1465.54 ms) | 698.2 tok/s (1466.65 ms) | +0.07% | 26.52 tok/s (@1088) | 25.80 tok/s (@1088) | 25.80 tok/s (@1088) |
| Full `T=3` | 3072 | 703.4 tok/s (4367.17 ms) | 673.6 tok/s (4560.87 ms) | 675.2 tok/s (4550.08 ms) | -0.24% | 26.33 tok/s (@3136) | 24.97 tok/s (@3136) | 25.00 tok/s (@3136) |
| Full `T=3` | 8192 | 678.6 tok/s (12071.66 ms) | 640.5 tok/s (12790.26 ms) | 640.8 tok/s (12784.85 ms) | -0.05% | 25.92 tok/s (@8256) | 24.88 tok/s (@8256) | 24.90 tok/s (@8256) |
| Skip-Prefill | 1024 | 1014.6 tok/s (1009.31 ms) | 991.8 tok/s (1032.44 ms) | 992.9 tok/s (1031.35 ms) | -0.11% | 26.67 tok/s (@1088) | 25.97 tok/s (@1088) | 25.98 tok/s (@1088) |
| Skip-Prefill | 3072 | 1056.7 tok/s (2907.08 ms) | 1005.5 tok/s (3055.25 ms) | 1008.1 tok/s (3047.17 ms) | -0.26% | 26.47 tok/s (@3136) | 25.11 tok/s (@3136) | 25.14 tok/s (@3136) |
| Skip-Prefill | 8192 | 1036.6 tok/s (7902.41 ms) | 968.0 tok/s (8462.82 ms) | 969.5 tok/s (8449.88 ms) | -0.15% | 26.11 tok/s (@8256) | 25.03 tok/s (@8256) | 25.03 tok/s (@8256) |

## 総合結論

1. **完全 2×3 総合順位（精度面, `24K` コンテキスト範囲）**: **`M4_dense_skip` (`11.00/12`, `91.7%`) ≒ `M3_dense_full` (`10.94/12`, `91.1%`) ＞ `M1_qsa_full` (`10.00/12`, `83.3%`) ＞ `M2_qsa_skip` (`9.17/12`, `76.4%`) ＝ `M0_dense_noloop` (`9.17/12`, `76.4%`) ＞ `M0_qsa_noloop` (`9.00/12`, `75.0%`)**。
2. **Looped v3.1 (`T=3`) の効果は Dense / QSA の双方で再現（特に Dense で顕著）**: Loop なしは Dense (`9.17/12`, 思考平均 `2341.9t`, 3問打ち切り)・QSA (`9.00/12`, 思考平均 `2411.8t`, 2問打ち切り + `A3` 誤答) ともに平均思考長が最も長く迷走しやすい。Full `T=3` を載せることで **Dense +1.77pt（`10.94/12`, 思考平均 `1440.1t`）/ QSA +1.00pt（`10.00/12`, 思考平均 `1766.8t`）** へ改善し、`M4_dense_skip` で最高 **`11.00/12`（完全正解 `11/12`）** を記録。
3. **No-Loop における Dense vs QSA の素のオーバーヘッド**: 同じ Loop なし同士で比べると、`M0_dense_noloop` (`TG 87.86`, `10-16K PP 958.8`, `408.8s`) vs `M0_qsa_noloop` (`TG 80.01`, `10-16K PP 920.1`, `459.5s`) となり、長文 PP 差は **約4%**、`TG` 加重差は約9%（`M0_qsa_noloop` は `B3` の `5120t` 打ち切りで MTP が `65.0% / 64.89 tok/s` に落ちた影響が大きく、正常完走問では ~77〜89 tok/s で Looped 同士と同様の ~5% 差に収まる）。
4. **Loop `T=3` の速度コスト（1.56×）は層数増加と一致**: コア 16層（`[24,40)`）の3周実行（64層 → 実質96層＝1.50×）＋LoRA/Mixer に由来し、Dense No-Loop `87.86 tok/s` 対 Loop `56.34/56.02 tok/s`（1.56×）、QSA No-Loop `80.01 tok/s` 対 Loop `53.44/53.31 tok/s`（1.50×）と整合。一方、`--loop-skip-prefill` を使えば長文 PP は Dense (`955.2 vs 958.8 tok/s`)・QSA (`917.6 vs 920.1 tok/s`) ともに No-Loop と同等に維持できる。
5. **Full vs LoopSkip の時間逆転とトータル時間**: Skip は PP を **1.52×** 短縮（`16K`: `26.3s → 17.3s`）する一方、思考長中央値が **1.65〜2.08×** 増加するため 12問総時間は Full `T=3` が最短。さらに **`M3_dense_full` (`473.2s`) は `M0_qsa_noloop` (`459.5s`) とほぼ同じ総時間（+13.7s）で `10.94/12` vs `9.00/12` を達成** している。

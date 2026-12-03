# Step 0a: QSA-MLA B4 × Looped (`T=1/2/3`) & ゼロ KV-LoRA 切り分け実験記録

`2026-12-03` に [MLA+QSA-Native Looped Adapter Design Review](../../LOOPED_MLA_QSA_DESIGN_REVIEW.md) の Step 0a として、エンジンコード一切無改造のまま `z170-desktop1729` の **GPU 0 (`Tesla V100-PCIE-32GB`) と GPU 1 (`Tesla PG500-216`)** で計 9 構成 × 12 問 = **108 試技** を実行した結果。

## 計測環境・共通条件

- **リポジトリ / バイナリ**: `z170-desktop1729:/home/ryu/projects/IKISUGI` (`feat/qsa27b-looped-v31`, バイナリ `strata-qsa27b` (`engine/build-sm70/strata-qsa27b`) — コミット `ca944e6` ビルド)
- **MLA-B4 モデル**: `/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf`（既定 `kv=int4` = `c_kv Q4_0` + `k_rope Q8_0` + Exact 256-dim KNorm、`S5` のみ `--mla-kv-q8 --mla-krope-fp16`）
- **QSA-GQA 対照モデル（Gap 1 切り分け `S7/S8`）**: `/mnt/data2/qsa27b/experiments/unsloth-ud-q4km-v100-20261105/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf` + `ckpt_200.safetensors` の `.self_attn.{k,v}_proj.lora_b` 14 テンソルを厳密 0 埋めした一時アダプタ（`S7/S8`）
- **共通推論設定**: `--serve --mtp-k 3 --draft-vocab-file /mnt/data2/qsa27b/draft_vocab_48k_v2.txt --max-context 24576 --chunk 1024`, Greedy (`temperature=0`), `max_new=5120`, 全問 `reuse=0` / `resume_pos=0` アサート
- **参照データ**: 同一 GPU 0・同一 12 問ハーネスの Dense / QSA-GQA 比較値は [2×3 マトリクス比較](../2026-12-03-qwen27b-4model-duel/README.md) から引用
- **成果物**: [`run_step0a.py`](run_step0a.py)、[`step0a_results.json`](step0a_results.json)（108 試技）

## Table 1: GPU 0 (`Tesla V100-PCIE-32GB`) 本線比較 — `MLA-B4` (`S0..S4`) vs `M0..M4` 参照

> **注意:** ここにある全行は **同一 GPU 0 (`Tesla V100-PCIE-32GB`)** 上での計測値。

| モデルID | ベース / 構成 | スコア (/12) | 得点率 | 完全正解 | `length`打切 | MTP受容 (加重) | Decode (加重 tok/s) | Prefill全体 (tok/s) | 10-16K PP (tok/s) | 思考長 (平均 / 中央値) | 合計Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S0_mla_t1`** | MLA-B4 (`Q4_0`/`Q8_0`) `T=1` (No Loop) | **7.17** | **59.7%** | 7/12 | 4 | 80.02% | 78.38 | 894.2 | 940.8 | 2449.6 / 1249.5 | 463.4 |
| **`S1_mla_t2_full`** | MLA-B4 (`Q4_0`/`Q8_0`) `T=2, ω=0.15` Full | **8.50** | **70.8%** | 8/12 | 2 | 83.34% | 62.75 | 708.2 | 743.9 | 1913.2 / 864.0 | 505.2 |
| **`S2_mla_t2_skip`** | MLA-B4 (`Q4_0`/`Q8_0`) `T=2, ω=0.15` Skip | **10.75** | **89.6%** | 10/12 | 1 | 82.58% | 62.54 | 888.5 | 938.2 | 1973.9 / 1524.5 | 505.9 |
| **`S3_mla_t3_full`** | MLA-B4 (`Q4_0`/`Q8_0`) `T=3, ω=0.15` Full | **8.92** | **74.3%** | 7/12 | 3 | 84.29% | 52.67 | 587.7 | 617.0 | 1725.8 / 724.5 | 547.9 |
| **`S4_mla_t3_skip`** | MLA-B4 (`Q4_0`/`Q8_0`) `T=3, ω=0.15` Skip | **9.00** | **75.0%** | 9/12 | 3 | 78.28% | 49.06 | 885.6 | 936.9 | 2259.7 / 1491.5 | 690.6 |
| `M0_dense_noloop` *(ref)* | Dense (`FP16` KV) `T=1` (No Loop) | 9.17 | 76.4% | 9/12 | 3 | 83.48% | 87.86 | 913.0 | 958.8 | 2341.9 / 1871.5 | 408.8 |
| `M0_qsa_noloop` *(ref)* | QSA-GQA (`FP16` KV) `T=1` (No Loop) | 9.00 | 75.0% | 9/12 | 2 | 80.79% | 80.01 | 878.1 | 920.1 | 2411.8 / 1768.5 | 459.5 |
| `M1_qsa_full` *(ref)* | QSA-GQA (`FP16` KV) `T=3, ω=0.15` Full | 10.00 | 83.3% | 10/12 | 2 | 83.30% | 53.44 | 576.6 | 603.9 | 1766.8 / 731.5 | 556.0 |
| `M2_qsa_skip` *(ref)* | QSA-GQA (`FP16` KV) `T=3, ω=0.15` Skip | 9.17 | 76.4% | 9/12 | 3 | 84.11% | 53.31 | 870.0 | 917.6 | 2172.6 / 1205.0 | 625.6 |
| `M3_dense_full` *(ref)* | Dense (`FP16` KV) `T=3, ω=0.15` Full | 10.94 | 91.1% | 9/12 | 1 | 84.19% | 56.34 | 597.1 | 627.0 | 1440.1 / 745.5 | 473.2 |
| `M4_dense_skip` *(ref)* | Dense (`FP16` KV) `T=3, ω=0.15` Skip | 11.00 | 91.7% | 11/12 | 1 | 83.53% | 56.02 | 903.8 | 955.2 | 1807.9 / 1554.0 | 522.5 |

## Table 2: GPU 1 (`Tesla PG500-216`) アブレーション — 量子化 / `LoopCD` / KV-LoRA ゼロ化

> **GPU 分離注記:** `S5..S8` は **`GPU 1: Tesla PG500-216`** での計測値であり、tok/s・Wall 時間は `GPU 0: V100-PCIE-32GB`（`S3`, `M1`, `M2` 等）とハードウェアが違うため参考比較のみ（スコア・打ち切り・思考長など決定論的挙動が主比較対象）。

| モデルID | GPU | 比較対象 (対照) | 実験の狙い | スコア (/12) | 得点率 | 完全正解 | `length`打切 | MTP受容 (加重) | Decode (加重 tok/s) | 10-16K PP (tok/s) | 思考長 (平均 / 中央値) | Wall (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S5_mla_t3_full_q8fp16`** | GPU 1 (PG500-216) | `S3_mla_t3_full` (8.92) | `Q4_0/Q8_0` → `Q8_0/FP16` 量子化誤差蓄積テスト | **10.33** | 86.1% | 9/12 | 1 | 81.94% | 46.90 | 561.4 | 1473.2 / 911.5 | 571.4 |
| **`S6_mla_t3_full_w0`** | GPU 1 (PG500-216) | `S3_mla_t3_full` (8.92) | `LoopCD ω=0.0` vs `0.15` 効果確認 | **8.40** | 70.0% | 7/12 | 1 | 84.73% | 47.96 | 555.3 | 1468.1 / 652.5 | 559.8 |
| **`S7_qsa_t3_full_zerokv`** | GPU 1 (PG500-216) | `M1_qsa_full` (10.00) | Gap 1 切り分け (`QSA-GQA` で K/V `lora_b=0`) | **9.83** | 81.9% | 9/12 | 1 | 83.94% | 48.68 | 544.5 | 1510.5 / 773.5 | 546.7 |
| **`S8_qsa_t3_skip_zerokv`** | GPU 1 (PG500-216) | `M2_qsa_skip` (9.17) | Gap 1 切り分け (`Skip` で K/V `lora_b=0`) | **10.00** | 83.3% | 10/12 | 2 | 80.25% | 46.51 | 826.6 | 1921.8 / 1269.5 | 637.2 |

## Table 3: カテゴリ別スコア・10K〜16K 長文詳細 (`S0..S8`)

| モデルID | GPU | A:数理 (/3) | B:実装 (/3) | C:長文 (/3) | D:日本語 (/3) | C1 10,320t PP | C2 13,060t PP | C3 16,321t PP | C群 Decode平均 | C群 MTP加重 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S0_mla_t1` | GPU 0 (V100-PCIE) | 1.00 | 1.00 | 3.00 | 2.17 | 925.7 | 946.4 | 946.1 | 76.94 | 82.92% |
| `S1_mla_t2_full` | GPU 0 (V100-PCIE) | 2.00 | 1.33 | 3.00 | 2.17 | 731.5 | 749.3 | 747.6 | 61.05 | 84.21% |
| `S2_mla_t2_skip` | GPU 0 (V100-PCIE) | 2.00 | 2.75 | 3.00 | 3.00 | 922.2 | 945.5 | 942.7 | 61.21 | 83.72% |
| `S3_mla_t3_full` | GPU 0 (V100-PCIE) | 1.00 | 2.42 | 3.00 | 2.50 | 607.0 | 621.2 | 620.0 | 51.55 | 84.26% |
| `S4_mla_t3_skip` | GPU 0 (V100-PCIE) | 2.00 | 1.00 | 3.00 | 3.00 | 920.1 | 942.8 | 943.1 | 50.99 | 83.68% |
| `S5_mla_t3_full_q8fp16` | GPU 1 (PG500-216) | 2.00 | 2.33 | 3.00 | 3.00 | 552.2 | 565.7 | 563.9 | 45.87 | 82.38% |
| `S6_mla_t3_full_w0` | GPU 1 (PG500-216) | 1.00 | 1.40 | 3.00 | 3.00 | 546.5 | 559.4 | 557.6 | 46.40 | 83.56% |
| `S7_qsa_t3_full_zerokv` | GPU 1 (PG500-216) | 2.00 | 1.83 | 3.00 | 3.00 | 538.5 | 547.6 | 545.8 | 47.28 | 84.25% |
| `S8_qsa_t3_skip_zerokv` | GPU 1 (PG500-216) | 2.00 | 2.00 | 3.00 | 3.00 | 816.0 | 832.2 | 828.9 | 47.22 | 83.33% |

## Table 4: 失点・部分点ケース全件サマリー (`S0..S8`)

| モデルID | タスク | Score | Finish | 思考 / 出力 | 判定詳細 |
| --- | --- | ---: | --- | ---: | --- |
| `S0_mla_t1` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S0_mla_t1` | `A3_probability_game` | 0.00 | `stop` | 1437 / 666 | `final='ANSWER: 258/7'` |
| `S0_mla_t1` | `B1_interval_weighted` | 0.00 | `length` | 5120 / 0 | `no python block` |
| `S0_mla_t1` | `B3_expr_eval_compiler` | 0.00 | `length` | 5120 / 0 | `no python block` |
| `S0_mla_t1` | `D2_ja_strict_format` | 0.17 | `length` | 5120 / 0 | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `S1_mla_t2_full` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S1_mla_t2_full` | `B1_interval_weighted` | 0.33 | `stop` | 139 / 616 | `4/12 (t3:sum 12 != total 22; t4:sum 16 != total 33; t6:sum 12 != total 21)` |
| `S1_mla_t2_full` | `B3_expr_eval_compiler` | 0.00 | `stop` | 2733 / 1041 | `0/16 (c0:exc=cannot access local variable 'pos' where it is not associated with a value; c1:exc=cannot access local variable 'pos' where it is not associated with a value; c2:exc=cannot access local variable 'pos' where it is not associated with a value)` |
| `S1_mla_t2_full` | `D2_ja_strict_format` | 0.17 | `length` | 5120 / 0 | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `S2_mla_t2_skip` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S2_mla_t2_skip` | `B1_interval_weighted` | 0.75 | `stop` | 1936 / 426 | `9/12 (t8:indices not strictly increasing; t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `S3_mla_t3_full` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S3_mla_t3_full` | `A3_probability_game` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S3_mla_t3_full` | `B1_interval_weighted` | 0.83 | `stop` | 138 / 671 | `10/12 (t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `S3_mla_t3_full` | `B2_bugfix_lru_ttl` | 0.58 | `stop` | 104 / 309 | `7/12 (t0:AssertionError; t3:AssertionError; t4:AssertionError)` |
| `S3_mla_t3_full` | `D2_ja_strict_format` | 0.50 | `length` | 5043 / 76 | `3/6 (lines=3 lens=[48, 47, 41] req=False forbid=True period=False)` |
| `S4_mla_t3_skip` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S4_mla_t3_skip` | `B1_interval_weighted` | 0.00 | `length` | 5120 / 0 | `no python block` |
| `S4_mla_t3_skip` | `B3_expr_eval_compiler` | 0.00 | `length` | 4505 / 614 | `no python block` |
| `S5_mla_t3_full_q8fp16` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S5_mla_t3_full_q8fp16` | `B1_interval_weighted` | 0.75 | `stop` | 131 / 679 | `9/12 (t8:indices not strictly increasing; t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `S5_mla_t3_full_q8fp16` | `B2_bugfix_lru_ttl` | 0.58 | `stop` | 104 / 318 | `7/12 (t0:AssertionError; t3:AssertionError; t4:AssertionError)` |
| `S6_mla_t3_full_w0` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S6_mla_t3_full_w0` | `A3_probability_game` | 0.00 | `stop` | 2218 / 800 | `final='ANSWER: 258/7'` |
| `S6_mla_t3_full_w0` | `B1_interval_weighted` | 0.75 | `stop` | 129 / 626 | `9/12 (t8:indices not strictly increasing; t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `S6_mla_t3_full_w0` | `B2_bugfix_lru_ttl` | 0.58 | `stop` | 104 / 309 | `7/12 (t0:AssertionError; t3:AssertionError; t4:AssertionError)` |
| `S6_mla_t3_full_w0` | `B3_expr_eval_compiler` | 0.06 | `stop` | 361 / 1168 | `1/16 (c0:exc=cannot access local variable 'pos' where it is not associated with a value; c1:exc=cannot access local variable 'pos' where it is not associated with a value; c2:exc=cannot access local variable 'pos' where it is not associated with a value)` |
| `S7_qsa_t3_full_zerokv` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S7_qsa_t3_full_zerokv` | `B2_bugfix_lru_ttl` | 0.83 | `stop` | 291 / 269 | `10/12 (t4:AssertionError; t8:AssertionError)` |
| `S7_qsa_t3_full_zerokv` | `B3_expr_eval_compiler` | 0.00 | `stop` | 147 / 792 | `0/16 (c0:exc=cannot access local variable 'pos' where it is not associated with a value; c1:exc=cannot access local variable 'pos' where it is not associated with a value; c2:exc=cannot access local variable 'pos' where it is not associated with a value)` |
| `S8_qsa_t3_skip_zerokv` | `A2_dp_combinatorics` | 0.00 | `length` | 5120 / 0 | `mismatch last=''` |
| `S8_qsa_t3_skip_zerokv` | `B3_expr_eval_compiler` | 0.00 | `length` | 5120 / 0 | `no python block` |

## Table 5: Step 0a 全 108 試技詳細 (`S0..S8` × 12問)

| タスク | 入力長 | モデルID | GPU | Score | PP (tok/s) | Decode (tok/s) | Wall (s) | 思考長 | 出力長 | MTP Accepted/Offered (%) | Finish | 判定詳細 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `A1_modular_system` | 123 | `S0_mla_t1` | GPU 0 | 1.00 | 208.5 | 85.39 | 19.12 | 1062 | 515 | 1120/1311 (85.4%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S0_mla_t1` | GPU 0 | 0.00 | 259.0 | 77.39 | 66.63 | 5120 | 0 | 3470/4430 (78.3%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S0_mla_t1` | GPU 0 | 0.00 | 259.1 | 82.61 | 25.96 | 1437 | 666 | 1462/1758 (83.2%) | `stop` | `final='ANSWER: 258/7'` |
| `B1_interval_weighted` | 156 | `S0_mla_t1` | GPU 0 | 0.00 | 340.2 | 76.21 | 67.70 | 5120 | 0 | 3438/4463 (77.0%) | `length` | `no python block` |
| `B2_bugfix_lru_ttl` | 459 | `S0_mla_t1` | GPU 0 | 1.00 | 721.3 | 77.13 | 38.86 | 2612 | 330 | 1987/2570 (77.3%) | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `S0_mla_t1` | GPU 0 | 0.00 | 452.6 | 75.12 | 68.67 | 5120 | 0 | 3422/4556 (75.1%) | `length` | `no python block` |
| `C1_longctx_10k_ledger` | 10,320 | `S0_mla_t1` | GPU 0 | 1.00 | 925.7 | 72.41 | 32.43 | 982 | 553 | 1017/1305 (77.9%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S0_mla_t1` | GPU 0 | 1.00 | 946.4 | 80.54 | 26.35 | 652 | 352 | 713/803 (88.8%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S0_mla_t1` | GPU 0 | 1.00 | 946.1 | 77.88 | 30.16 | 577 | 422 | 707/831 (85.1%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S0_mla_t1` | GPU 0 | 1.00 | 604.2 | 81.57 | 10.23 | 698 | 85 | 543/663 (81.9%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S0_mla_t1` | GPU 0 | 0.17 | 629.3 | 83.85 | 61.67 | 5120 | 0 | 3618/4140 (87.4%) | `length` | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `D3_ja_spec_audit` | 338 | `S0_mla_t1` | GPU 0 | 1.00 | 611.9 | 77.41 | 15.57 | 895 | 261 | 773/1000 (77.3%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `S1_mla_t2_full` | GPU 0 | 1.00 | 187.2 | 67.06 | 54.42 | 3057 | 543 | 2597/2934 (88.5%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S1_mla_t2_full` | GPU 0 | 0.00 | 207.0 | 60.01 | 85.91 | 5120 | 0 | 3475/4423 (78.6%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S1_mla_t2_full` | GPU 0 | 1.00 | 207.2 | 64.21 | 59.01 | 2957 | 792 | 2632/3097 (85.0%) | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `S1_mla_t2_full` | GPU 0 | 0.33 | 271.6 | 63.39 | 12.59 | 139 | 616 | 524/647 (81.0%) | `stop` | `4/12 (t3:sum 12 != total 22; t4:sum 16 != total 33; t6:sum 12 != total 21)` |
| `B2_bugfix_lru_ttl` | 459 | `S1_mla_t2_full` | GPU 0 | 1.00 | 569.6 | 65.76 | 7.73 | 120 | 329 | 319/374 (85.3%) | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `S1_mla_t2_full` | GPU 0 | 0.00 | 353.4 | 59.79 | 63.81 | 2733 | 1041 | 2542/3245 (78.3%) | `stop` | `0/16 (c0:exc=cannot access local variable 'pos' where it is not associated with a value; c1:exc=cannot access local variable 'pos' where it is not associated with a value; c2:exc=cannot access local variable 'pos' where it is not associated with a value)` |
| `C1_longctx_10k_ledger` | 10,320 | `S1_mla_t2_full` | GPU 0 | 1.00 | 731.5 | 58.22 | 40.44 | 1012 | 515 | 1037/1293 (80.2%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S1_mla_t2_full` | GPU 0 | 1.00 | 749.3 | 63.20 | 32.98 | 620 | 356 | 697/787 (88.6%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S1_mla_t2_full` | GPU 0 | 1.00 | 747.6 | 61.72 | 39.77 | 693 | 408 | 784/910 (86.2%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S1_mla_t2_full` | GPU 0 | 1.00 | 475.0 | 63.42 | 13.43 | 716 | 85 | 558/680 (82.1%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S1_mla_t2_full` | GPU 0 | 0.17 | 501.6 | 65.91 | 78.45 | 5120 | 0 | 3656/4137 (88.4%) | `length` | `1/6 (lines=0 lens=[] req=False forbid=True period=False)` |
| `D3_ja_spec_audit` | 338 | `S1_mla_t2_full` | GPU 0 | 1.00 | 485.2 | 59.75 | 16.70 | 672 | 278 | 633/815 (77.7%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 214.8 | 66.76 | 28.57 | 1266 | 598 | 1332/1531 (87.0%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S2_mla_t2_skip` | GPU 0 | 0.00 | 246.1 | 63.38 | 81.29 | 5120 | 0 | 3582/4260 (84.1%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 246.5 | 61.73 | 54.31 | 2565 | 754 | 2283/2835 (80.5%) | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `S2_mla_t2_skip` | GPU 0 | 0.75 | 324.1 | 61.94 | 38.71 | 1936 | 426 | 1619/2012 (80.5%) | `stop` | `9/12 (t8:indices not strictly increasing; t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `B2_bugfix_lru_ttl` | 459 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 687.2 | 61.39 | 35.28 | 1783 | 336 | 1452/1823 (79.6%) | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 422.8 | 60.66 | 55.73 | 2567 | 778 | 2287/2911 (78.6%) | `stop` | `16/16` |
| `C1_longctx_10k_ledger` | 10,320 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 922.2 | 57.95 | 38.34 | 979 | 588 | 1061/1344 (78.9%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 945.5 | 63.96 | 29.13 | 634 | 339 | 701/786 (89.2%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 942.7 | 61.70 | 35.37 | 660 | 448 | 789/917 (86.0%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 579.1 | 63.92 | 14.75 | 815 | 85 | 629/753 (83.5%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 606.3 | 64.42 | 75.59 | 4709 | 117 | 3407/3969 (85.8%) | `stop` | `6/6 (lines=4 lens=[48, 52, 56, 50] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `S2_mla_t2_skip` | GPU 0 | 1.00 | 585.0 | 61.43 | 18.81 | 653 | 461 | 758/956 (79.3%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `S3_mla_t3_full` | GPU 0 | 1.00 | 160.1 | 54.08 | 30.77 | 1058 | 559 | 1141/1334 (85.5%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S3_mla_t3_full` | GPU 0 | 0.00 | 171.0 | 53.13 | 97.08 | 5120 | 0 | 3608/4243 (85.0%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S3_mla_t3_full` | GPU 0 | 0.00 | 171.3 | 51.55 | 100.05 | 5120 | 0 | 3560/4366 (81.5%) | `length` | `mismatch last=''` |
| `B1_interval_weighted` | 156 | `S3_mla_t3_full` | GPU 0 | 0.83 | 226.8 | 52.47 | 16.22 | 138 | 671 | 562/696 (80.7%) | `stop` | `10/12 (t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `B2_bugfix_lru_ttl` | 459 | `S3_mla_t3_full` | GPU 0 | 0.58 | 469.3 | 53.13 | 8.87 | 104 | 309 | 292/349 (83.7%) | `stop` | `7/12 (t0:AssertionError; t3:AssertionError; t4:AssertionError)` |
| `B3_expr_eval_compiler` | 207 | `S3_mla_t3_full` | GPU 0 | 1.00 | 298.7 | 50.86 | 31.54 | 476 | 1087 | 1062/1333 (79.7%) | `stop` | `16/16` |
| `C1_longctx_10k_ledger` | 10,320 | `S3_mla_t3_full` | GPU 0 | 1.00 | 607.0 | 49.62 | 48.26 | 1035 | 510 | 1072/1329 (80.7%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S3_mla_t3_full` | GPU 0 | 1.00 | 621.2 | 53.77 | 38.55 | 612 | 324 | 678/757 (89.6%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S3_mla_t3_full` | GPU 0 | 1.00 | 620.0 | 51.25 | 45.51 | 555 | 422 | 696/817 (85.2%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S3_mla_t3_full` | GPU 0 | 1.00 | 395.0 | 52.46 | 16.74 | 743 | 85 | 577/700 (82.4%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S3_mla_t3_full` | GPU 0 | 0.50 | 416.9 | 55.39 | 93.36 | 5043 | 76 | 3682/4096 (89.9%) | `length` | `3/6 (lines=3 lens=[48, 47, 41] req=False forbid=True period=False)` |
| `D3_ja_spec_audit` | 338 | `S3_mla_t3_full` | GPU 0 | 1.00 | 403.9 | 49.37 | 20.93 | 706 | 280 | 657/844 (77.8%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 209.3 | 54.90 | 30.94 | 1048 | 613 | 1186/1381 (85.9%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S4_mla_t3_skip` | GPU 0 | 0.00 | 238.7 | 50.73 | 101.46 | 5120 | 0 | 3522/4383 (80.4%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 239.0 | 52.96 | 51.74 | 1835 | 875 | 1899/2277 (83.4%) | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `S4_mla_t3_skip` | GPU 0 | 0.00 | 318.1 | 40.29 | 127.64 | 5120 | 0 | 2897/4629 (62.6%) | `length` | `no python block` |
| `B2_bugfix_lru_ttl` | 459 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 676.6 | 51.26 | 42.58 | 1838 | 304 | 1475/1830 (80.6%) | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `S4_mla_t3_skip` | GPU 0 | 0.00 | 421.8 | 49.99 | 102.99 | 4505 | 614 | 3488/4409 (79.1%) | `length` | `no python block` |
| `C1_longctx_10k_ledger` | 10,320 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 920.1 | 48.12 | 48.13 | 1148 | 622 | 1197/1516 (79.0%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 942.8 | 53.19 | 35.43 | 788 | 353 | 820/922 (88.9%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 943.1 | 51.66 | 39.23 | 660 | 466 | 804/933 (86.2%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 567.8 | 50.69 | 14.97 | 638 | 85 | 494/624 (79.2%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 594.4 | 52.58 | 69.52 | 3499 | 119 | 2530/3014 (83.9%) | `stop` | `6/6 (lines=4 lens=[55, 64, 55, 55] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `S4_mla_t3_skip` | GPU 0 | 1.00 | 574.7 | 49.21 | 25.99 | 917 | 327 | 831/1090 (76.2%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8);` |
| `A1_modular_system` | 123 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 139.0 | 50.21 | 37.33 | 1187 | 638 | 1306/1493 (87.5%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S5_mla_t3_full_q8fp16` | GPU 1 | 0.00 | 146.9 | 46.02 | 112.07 | 5120 | 0 | 3535/4431 (79.8%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 147.0 | 47.51 | 60.91 | 1986 | 867 | 1987/2401 (82.8%) | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `S5_mla_t3_full_q8fp16` | GPU 1 | 0.75 | 201.0 | 49.14 | 17.38 | 131 | 679 | 573/680 (84.3%) | `stop` | `9/12 (t8:indices not strictly increasing; t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `B2_bugfix_lru_ttl` | 459 | `S5_mla_t3_full_q8fp16` | GPU 1 | 0.58 | 423.4 | 47.20 | 10.15 | 104 | 318 | 294/365 (80.5%) | `stop` | `7/12 (t0:AssertionError; t3:AssertionError; t4:AssertionError)` |
| `B3_expr_eval_compiler` | 207 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 258.4 | 46.26 | 33.63 | 474 | 1039 | 1034/1301 (79.5%) | `stop` | `16/16` |
| `C1_longctx_10k_ledger` | 10,320 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 552.2 | 42.88 | 52.14 | 917 | 512 | 963/1257 (76.6%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 565.7 | 48.37 | 44.01 | 651 | 355 | 725/816 (88.8%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 563.9 | 46.36 | 51.33 | 610 | 422 | 734/867 (84.7%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 363.4 | 45.34 | 22.89 | 906 | 85 | 671/858 (78.2%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 381.6 | 48.15 | 94.78 | 4398 | 115 | 3196/3800 (84.1%) | `stop` | `6/6 (lines=4 lens=[60, 41, 53, 59] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `S5_mla_t3_full_q8fp16` | GPU 1 | 1.00 | 368.9 | 45.53 | 34.80 | 1194 | 343 | 1044/1334 (78.3%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8);` |
| `A1_modular_system` | 123 | `S6_mla_t3_full_w0` | GPU 1 | 1.00 | 140.5 | 51.75 | 64.08 | 2667 | 599 | 2386/2598 (91.8%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S6_mla_t3_full_w0` | GPU 1 | 0.00 | 146.8 | 48.21 | 107.02 | 5120 | 0 | 3619/4264 (84.9%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S6_mla_t3_full_w0` | GPU 1 | 0.00 | 147.0 | 47.32 | 64.64 | 2218 | 800 | 2099/2528 (83.0%) | `stop` | `final='ANSWER: 258/7'` |
| `B1_interval_weighted` | 156 | `S6_mla_t3_full_w0` | GPU 1 | 0.75 | 201.4 | 46.47 | 17.14 | 129 | 626 | 520/647 (80.4%) | `stop` | `9/12 (t8:indices not strictly increasing; t10:indices not strictly increasing; t11:indices not strictly increasing)` |
| `B2_bugfix_lru_ttl` | 459 | `S6_mla_t3_full_w0` | GPU 1 | 0.58 | 423.6 | 48.70 | 9.69 | 104 | 309 | 294/345 (85.2%) | `stop` | `7/12 (t0:AssertionError; t3:AssertionError; t4:AssertionError)` |
| `B3_expr_eval_compiler` | 207 | `S6_mla_t3_full_w0` | GPU 1 | 0.06 | 258.5 | 45.82 | 34.30 | 361 | 1168 | 1045/1332 (78.5%) | `stop` | `1/16 (c0:exc=cannot access local variable 'pos' where it is not associated with a value; c1:exc=cannot access local variable 'pos' where it is not associated with a value; c2:exc=cannot access local variable 'pos' where it is not associated with a value)` |
| `C1_longctx_10k_ledger` | 10,320 | `S6_mla_t3_full_w0` | GPU 1 | 1.00 | 546.5 | 44.64 | 55.39 | 1105 | 519 | 1122/1405 (79.9%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S6_mla_t3_full_w0` | GPU 1 | 1.00 | 559.4 | 48.22 | 43.54 | 612 | 356 | 698/787 (88.7%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S6_mla_t3_full_w0` | GPU 1 | 1.00 | 557.6 | 46.33 | 50.48 | 555 | 422 | 696/819 (85.0%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S6_mla_t3_full_w0` | GPU 1 | 1.00 | 364.3 | 46.62 | 17.05 | 662 | 85 | 516/638 (80.9%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S6_mla_t3_full_w0` | GPU 1 | 1.00 | 382.0 | 49.22 | 73.24 | 3441 | 113 | 2534/2902 (87.3%) | `stop` | `6/6 (lines=4 lens=[52, 53, 38, 56] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `S6_mla_t3_full_w0` | GPU 1 | 1.00 | 369.2 | 45.47 | 23.20 | 643 | 365 | 684/870 (78.6%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 144.3 | 51.85 | 65.47 | 2913 | 432 | 2427/2714 (89.4%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S7_qsa_t3_full_zerokv` | GPU 1 | 0.00 | 146.6 | 47.14 | 109.44 | 5120 | 0 | 3540/4391 (80.6%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 146.8 | 48.51 | 63.36 | 2229 | 803 | 2114/2534 (83.4%) | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 201.2 | 45.23 | 14.26 | 96 | 508 | 406/551 (73.7%) | `stop` | `12/12` |
| `B2_bugfix_lru_ttl` | 459 | `S7_qsa_t3_full_zerokv` | GPU 1 | 0.83 | 425.0 | 48.67 | 12.71 | 291 | 269 | 390/470 (83.0%) | `stop` | `10/12 (t4:AssertionError; t8:AssertionError)` |
| `B3_expr_eval_compiler` | 207 | `S7_qsa_t3_full_zerokv` | GPU 1 | 0.00 | 257.2 | 48.75 | 20.19 | 147 | 792 | 655/792 (82.7%) | `stop` | `0/16 (c0:exc=cannot access local variable 'pos' where it is not associated with a value; c1:exc=cannot access local variable 'pos' where it is not associated with a value; c2:exc=cannot access local variable 'pos' where it is not associated with a value)` |
| `C1_longctx_10k_ledger` | 10,320 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 538.5 | 45.42 | 48.37 | 876 | 445 | 914/1137 (80.4%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 547.6 | 49.14 | 43.31 | 618 | 332 | 686/777 (88.3%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 545.8 | 47.27 | 50.23 | 518 | 437 | 679/791 (85.8%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 363.3 | 47.88 | 19.12 | 781 | 85 | 602/748 (80.5%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 380.3 | 51.53 | 76.11 | 3771 | 97 | 2796/3118 (89.7%) | `stop` | `6/6 (lines=4 lens=[41, 38, 36, 56] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `S7_qsa_t3_full_zerokv` | GPU 1 | 1.00 | 368.7 | 45.75 | 24.12 | 766 | 290 | 716/949 (75.4%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |
| `A1_modular_system` | 123 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 193.8 | 52.29 | 34.78 | 1374 | 406 | 1289/1447 (89.1%) | `stop` | `final='ANSWER: 3897'` |
| `A2_dp_combinatorics` | 109 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 0.00 | 205.9 | 47.17 | 109.16 | 5120 | 0 | 3548/4414 (80.4%) | `length` | `mismatch last=''` |
| `A3_probability_game` | 109 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 206.1 | 49.27 | 53.93 | 1838 | 787 | 1852/2226 (83.2%) | `stop` | `final='ANSWER: 129/4'` |
| `B1_interval_weighted` | 156 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 283.4 | 45.94 | 14.76 | 83 | 564 | 435/567 (76.7%) | `stop` | `12/12` |
| `B2_bugfix_lru_ttl` | 459 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 614.3 | 45.80 | 47.16 | 1784 | 336 | 1430/1840 (77.7%) | `stop` | `12/12` |
| `B3_expr_eval_compiler` | 207 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 0.00 | 367.1 | 39.91 | 128.93 | 5120 | 0 | 3116/4561 (68.3%) | `length` | `no python block` |
| `C1_longctx_10k_ledger` | 10,320 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 816.0 | 45.28 | 51.07 | 1165 | 569 | 1203/1526 (78.8%) | `stop` | `final='FINAL: POOL-14 / 2937'` |
| `C2_longctx_14k_codebase` | 13,060 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 832.2 | 49.28 | 37.13 | 671 | 379 | 754/835 (90.3%) | `stop` | `final='FINAL: 1207'` |
| `C3_longctx_16k_timeline` | 16,321 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 828.9 | 47.08 | 40.36 | 533 | 434 | 688/813 (84.6%) | `stop` | `exact FINAL: INC-104,INC-219,INC-588,INC-731 / 460` |
| `D1_ja_logic_zebra` | 331 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 520.4 | 48.49 | 16.55 | 681 | 85 | 536/654 (82.0%) | `stop` | `5/5 exact pure JSON` |
| `D2_ja_strict_format` | 351 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 546.4 | 52.26 | 74.05 | 3736 | 94 | 2782/3037 (91.6%) | `stop` | `6/6 (lines=4 lens=[41, 36, 36, 56] req=True forbid=True period=True)` |
| `D3_ja_spec_audit` | 338 | `S8_qsa_t3_skip_zerokv` | GPU 1 | 1.00 | 528.6 | 46.32 | 29.31 | 957 | 365 | 901/1176 (76.6%) | `stop` | `exact CONFLICTS: (2,6); (3,7); (4,8)` |

## 診断まとめ（Step 0b / Phase B5 判断への示唆）

1. **最大の当たり：`S2_mla_t2_skip` (`T=2` + Skip-Prefill) が `10.75/12` (`89.6%`, `10/12` 完全正解, 1 打切) で `MLA-B4` 最高スコア** — `T=3` (`S3`: `8.92/12`, `S4`: `9.00/12`)・`T=2 Full` (`S1`: `8.50/12`)・`T=1` (`S0`: `7.17/12`) を大きく上回り、Decode **`62.54 tok/s`**・10-16K PP **`938.2 tok/s`** と速い。さらに [設計レビュー](../../LOOPED_MLA_QSA_DESIGN_REVIEW.md) P1-7 の試算通り **`T=2` は Option 1（独立 KV）でも 1M コンテキストに収まる（`+2.29 GiB` < 空き `3.63 GiB`）**。
2. **`T=3` MLA-B4 (`Q4_0`/`Q8_0`) の劣化主因は「KV LoRA 欠落 (Gap 1)」ではなく「量子化誤差のパス蓄積」**:
   - `QSA-GQA` で K/V `lora_b` をゼロ化しても `S7_qsa_t3_full_zerokv` = **`9.83/12`**（対 `M1` `10.00`）、`S8_qsa_t3_skip_zerokv` = **`10.00/12`**（対 `M2` `9.17`）と全く崩れない。
   - 一方、同じ `MLA-B4` `T=3 Full` でも `--mla-kv-q8 --mla-krope-fp16` を付けた **`S5_mla_t3_full_q8fp16` は `8.92/12 → 10.33/12`（`+1.41` 点, 打切 `3→1`）** へ劇的に回復した。
3. **素の `MLA-B4` (`S0_mla_t1`) 自体が `T=1` で弱い（`7.17/12`, `4` 打切）**: `M0_qsa_noloop` (`9.00/12`) 比 `-1.83` 点。ただし 10–16K 長文 `C_long` は `S0..S8` 全構成で `3.00/3` 満点だった。また `S3` (`8.92`) / `S5` (`10.33`) / `S6` (`8.40`) で共通に `B2_bugfix_lru_ttl` が `7/12` (`think=104t`, `0.58`) に固定落下する挙動が出ており、Step 0b の PyTorch ハーネス（`<2K / 2-8K / 8-16K`）で MLA-B4 ベースの健全性（**G1**）と量子化パリティを検証する必要がある。
4. **`LoopCD ω=0.15` vs `ω=0.0` (`S3` `8.92` vs `S6` `8.40`)**: 未学習の `MLA-B4` 上では `ω=0.15` が悪さはしておらず、`S6` (`ω=0.0`) では `A3` 誤答 (`258/7`) と `B3` バグ (`1/16`) が発生した（`S3` では `B3 16/16`）。

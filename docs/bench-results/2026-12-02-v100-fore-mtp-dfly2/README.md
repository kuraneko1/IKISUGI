# FoRE (MTP + DFly2 2-Branch Speculative Decoding) 実機実装・再現性・ベンチマークアーカイブ

- **実験日**: 2026-12-02
- **ブランチ / コミット**: `feat/fore-mtp-dfly2` (`f16e1996b0d0f9896d68c78183c9eb9023aebcc3`, Phase 0 ベース `9bd6b5e`)
- **設計 PR**: `kuraneko1/qsa-mla#8` (`v2.1`, APPROVE / GO)
- **実験ホスト**: `z170-desktop1729` (GPU 0: `Tesla V100-PCIE-32GB`, GPU 1: `Tesla PG500-216`, `sm_70`, CUDA 13.0)
- **対象モデル**: `/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf`（48 GDN + 16 QSA v2 MLA + native MTP `blk.64` `Q6_K/Q8_0`）
- **ドラフター**:
  - `dfly2-p4`: `/mnt/data2/qsa27b/dfly2-runs/dfly2-p4/best.safetensors` + `/mnt/data2/qsa27b/draft_vocab_48k_v2.txt`
  - `dfly2-p5`: `/mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors`（`sha256: cf9ebe63...afb4c5`, `step=1500`, `last_loss=0.9470`, `best_tau=3.2926`）

---

## 1. ディレクトリ構成（生データ・構造化データ）

| ファイル | 内容 | 行数 / 概要 |
| --- | --- | --- |
| [`runs_longctx.csv`](./runs_longctx.csv) | 32K Greedy/Sampled・64K 充填・1M の全 58 実行（`p4` / `p5` / `--profile` 内訳・VRAM 空き含む） | 58 行 |
| [`runs_14prompts.csv`](./runs_14prompts.csv) | 14 プロンプト × 6 構成（`Plain` / `DFly2 p4` / `DFly2 p5` / `FoRE 1b` / `2a-mtp` / `2a`）の全 84 実行 | 84 行 |
| [`domain_summary.csv`](./domain_summary.csv) | 6 ドメイン別 + `OVERALL` 集計（`mean_tok_s`, `mean_tau`, `total_backoff`, `forks`, `b_hits`, `b_bonus`, 倍率） | 42 行 |
| [`parity_verification.json`](./parity_verification.json) | G2 自己テスト・Test B (`128/128`)・Test C (`--serve RESUME 165`)・`p5` (`256/256`)・14 問 (`70/70`) 検証記録 | JSON |
| [`metadata.json`](./metadata.json) | コミット SHA・ハードウェア・モデル/ドラフター・データセットパス | JSON |
| [`raw_logs/`](./raw_logs/) | `01_build_and_g2_selftest.txt` 〜 `06_bench_14prompts_p4_vs_p5.txt`（生コンソールログ全保存） | 6 ファイル |

---

## 2. 正当性・パリティ検証（品質劣化ゼロ）

1. **ビルド (`sm_70`)**: `BUILD_OK_0_SPILLS` — `k_gdn_tree_verify`, `k_qsa_mla_decode_splitk_wmma<..., IS_TREE=true>`, `k_mla_kv_compact_tree` 等すべてのカーネルでレジスタスピル `0 bytes`。
2. **G2 自己検証 (`--ctx 8192 --fore-self-test`, GPU 1)**:
   - `pos0=64..67` (`mod4 ∈ {0,1,2,3}`, `long_idx=0`) および `pos0=2046..2049`（`512→513` ブロック境界を跨ぐ `long_idx=0→1` 遷移）の **全 8 フェーズ PASS**（`G2a=5/5`, `G2b=8/8+swap`, `G2c=16/16+mtp`）。
3. **Greedy 一致検証（GPU 0）**:
   - `dfly2-p4` Test B（`32K`, `n=128`）: `1a`, `1b`, `1b+vis`, `2a(adapt/forced/+vis)`, `2a-mtp(adapt/forced)` **全 8 構成 `128/128` 完全一致**。
   - `dfly2-p5` Job A（`32K`, `n=256`）: `DFly2 p5`, `1b`, `1b+vis`, `2a`, `2a-mtp`, `2a-mtp+sl`, `2a-mtp+vis` **全 7 構成 `256/256` 完全一致**。
   - `dfly2-p4/p5` Job B（14 問, `--ctx 8192`, `n=256`）: **70 / 70 実行（合計 `17,920` トークン）Plain と完全一致**。
4. **Sampled & `--serve RESUME 165`（GPU 0）**:
   - Appendix A.5 の 2 段階無偏検証（ルートは純 `P_target` `sample_tokens`、勝者ブランチのみ枝別履歴で `sample_tokens_spec`）により `--temp 1.0 --top-k 20 --top-p 0.95` で正常生成。
   - `--serve` 2 ターン連続生成（Turn 1: 165 tok → 32 生成, Turn 2: 169 tok `RESUME 165` → 32 生成）で `FoRE 2a` / `FoRE 2a-mtp` とも **両ターン `32/32` 完全一致**。

---

## 3. 主要ベンチマーク結果（GPU 0: `Tesla V100-PCIE-32GB`）

### 3.1 多ドメイン 14 問比較（`--ctx 8192`, Greedy `n=256`, [`domain_summary.csv`](./domain_summary.csv)）

| ドメイン（問数） | `Plain` | `DFly2 p4 Q8` | `DFly2 p5 Q8` | **`FoRE 1b (p5)`** | `FoRE 2a-mtp (p5)` | `FoRE 2a (p5)` | `FoRE 1b` vs `p5` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ja_think` (3) | 40.44 | 43.55 (`1.581`) | 44.44 (`1.650`) | **50.04** (`1.946`) | 49.43 (`1.932`) | 48.36 (`2.001`) | **+12.6%** |
| `math_think` (2) | 40.43 | 50.06 (`2.014`) | 53.27 (`2.143`) | **58.91** (`2.421`) | 57.41 (`2.444`) | 55.10 (`2.409`) | **+10.6%** |
| `code_think` (3) | 40.45 | 54.85 (`2.194`) | 59.31 (`2.461`) | **62.01** (`2.582`) | 61.30 (`2.649`) | 59.63 (`2.646`) | **+4.6%** |
| `en_think` (3) | 40.42 | 43.28 (`1.531`) | 45.32 (`1.665`) | **49.93** (`1.876`) | 49.83 (`1.949`) | 46.07 (`1.898`) | **+10.2%** |
| `ja_nothink` (2) | 40.45 | 46.20 (`1.661`) | 45.20 (`1.664`) | **54.23** (`2.058`) | 44.79 (`1.681`) | 45.70 (`1.865`) | **+20.0%** |
| `ja_python` (1) | 40.41 | 54.03 (`2.108`) | 64.11 (`2.685`) | **68.27** (`2.865`) | 58.39 (`2.495`) | 62.68 (`2.723`) | **+6.5%** |
| **OVERALL (14)** | **40.43** (`1.000`) | **47.97** (`1.812`) | **50.59** (`1.973`) | **55.75** (`2.217`) | **53.18** (`2.167`) | **51.89** (`2.208`) | **+10.2%** |

- 全 14 問の退避トークン合計（`total_backoff`）: `DFly2 p4` **1,198** → `DFly2 p5` **1,059** → `FoRE 1b (p5)` **298**（**72% 削減**）。
- Branch B 救済実績: `FoRE 2a (p5)` で `618` 回分岐し **291 回救済 (`47.1%`, `+373` トークン)**、`FoRE 2a-mtp (p5)` で `339` 回分岐し **98 回救済 (`+107` トークン)**。

### 3.2 コンテキスト長別・`p4` vs `p5` スケーリング（[`runs_longctx.csv`](./runs_longctx.csv)）

| シナリオ | `Plain` | `MTP Q8` | `DFly2 p4` | `DFly2 p5` | **`FoRE 1b (p5)`** | **`FoRE 2a-mtp (p5)`** | `FoRE 2a (p5)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **32K Greedy** (`n=256`) | 40.46 | 67.59 (`3.263`) | 50.74 (`2.000`) | 53.96 (`2.247`) | **61.66** (`2.583`) | **61.63** (`2.612`) | 57.04 (`2.557`) |
| **32K Sampled** (`T=1.0`, `n=256`) | 40.24 | 64.19 (`3.413`) | 44.65 (`1.873`) | 47.83 (`2.179`) | **57.83** (`2.695`) | 53.15 (`2.583`) | 48.04 (`2.521`) |
| **64K 実充填** (`65,536 tok`, `n=32`) | 37.10 | **31.10** (`2.083`) | 47.18 (`2.214`) | **50.73** (`2.385`) | 41.93 (`2.357`) | 43.77 (`2.538`) | — (`p4`: 40.10) |
| **1M 確保** (`ctx=1M`, `n=64`) | — | — | 48.34 (`2.043`) | 49.94 (`2.286`) | **61.22** (`2.783`) | **60.65** (`2.783`) | 55.36 (`2.783`) |

- **1M メモリ余力**: `DFly2` の `5.72 GiB` に対し FoRE（MTP KV 込み）は **`3.23 GiB VRAM free`** を維持。
- **64K 実充填時のプロファイル内訳 (`DFly2 p5` vs `FoRE 2a-mtp p5` vs `MTP Q8`)**:
  - `MTP_Q8`: `mtp_layer=13.59 ms`（5 ステップの dense 65K KV スキャン）+ `head=5.07 ms` + `verify=45.79 ms` → **31.10 tok/s**（Plain 37.10 以下へ失速）
  - `FoRE 2a-mtp (p5)`: `mtp1=3.90 ms`（1 回のみ）+ `bb=3.16 ms` + `corr=0.96 ms` + `head=1.76 ms` + `verify=43.97 ms` → `mean_tau=2.538`, **43.77 tok/s**
  - `DFly2_p5_Q8`: `bb=3.30 ms` + `corr=1.27 ms` + `head=0.58 ms` + `verify=41.58 ms` → `mean_tau=2.385`, **50.73 tok/s**

---

## 4. 研究知見と次の仮説（今後の改善指針）

1. **実効スループットのクロスオーバー曲線**:
   - **短〜中 KV（〜32K 付近）かつ高 KV 確保（1M 初期〜中盤）**: `FoRE 1b (p5)` が 1 語目の高的中率（退避 72% 減・Sampled でも +20.9%）により **全方位で DFly2 単体を大幅に上回る**。
   - **実 KV が 64K 以上に充填された長文領域**: `MTP-1` 単ステップの dense KV スキャン（`3.9 ms`）＋ 248K `lm_head`（`1.7 ms`）の合計 `~5.6 ms/round` が、`p5` で改善した `DFly2` 1 語目精度（`mean_tau=2.385`）による増加分を上回るため、**64K 実充填時は MTP を切る `DFly2 p5` 単体が最速**。
   - → **次の一手（低コスト高効果）**: 現在の入力コンテキスト長 `pos` に応じた **自動ハイブリッド切替**（例: `pos < 48K` で `FoRE 1b` / `2a-mtp`、`pos >= 48K` で `DFly2` 単体）、および **MTP-1 アテンションの局所ウィンドウ化／Sparse 化**。
2. **可視プレフィックス（`--fore-vis`）と 48K ショートリスト（`--fore-mtp-shortlist`）**:
   - `--fore-mtp-shortlist` は `head` コストを `1.71 ms → 0.58 ms`（`-1.13 ms/round`）に削減できるが、語彙外トークンで `mean_tau` がわずかに下がる。`head` が支配的になる 64K 境界付近での評価余地がある。
   - `--fore-vis` は分岐時や `1b` の `mean_tau` を押し上げる（`32K-G p4` テスト時に `2.783`、14 問平均で同水準）一方、分岐時に DFly2 バックボーン再実行（`~3 ms`）が乗るため、現行では通常版 `1b` / `2a-mtp` がバランス最適。
3. **2 分岐 (`2a` / `2a-mtp`) のコスト対効果**:
   - 救済率は高い（`47.1%` / 分岐時）ものの、`verify(T=6→8)` に `+3〜5 ms` かかる。`--fore-fork-p1` をより厳しく（例: `0.40〜0.50`）設定し、かつ**候補長の上限を `len_b <= 2` に抑える**チューニングで、追加検証コストを抑えつつ救済トークンだけ拾える可能性がある。

---

## 5. 再現コマンド例（`z170-desktop1729` GPU 0）

```bash
BIN=/home/ryu/projects/IKISUGI-phase0/engine/build-sm70/strata-qsa27b
MOD=/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf
P5=/mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors
VOC=/mnt/data2/qsa27b/draft_vocab_48k_v2.txt

# 1) G2 自己検証
CUDA_VISIBLE_DEVICES=0 $BIN -m $MOD --ctx 8192 --fore-self-test

# 2) 32K Greedy + FoRE 1b (最速汎用設定)
CUDA_VISIBLE_DEVICES=0 $BIN -m $MOD --ctx 32768 --tokens-file /tmp/g0b_ja_prompt.tok -n 256 --profile \
  --dfly2 $P5 --dfly2-q8 --draft-vocab-file $VOC --fore-mode 1b

# 3) 32K Sampled + FoRE 1b
CUDA_VISIBLE_DEVICES=0 $BIN -m $MOD --ctx 32768 --tokens-file /tmp/g0b_ja_prompt.tok -n 256 --profile \
  --temp 1.0 --top-k 20 --top-p 0.95 --seed 42 --dfly2 $P5 --dfly2-q8 --draft-vocab-file $VOC --fore-mode 1b
```

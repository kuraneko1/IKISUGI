# モデル追加ルール (Model addition rules)

モデル (アーキテクチャ、variant、adapter) を追加・分割・変更する人とエージェント向けの必須ルールです。新しいモデルを足しても、既存モデルの正しさと速度が変わらないことを保証します。
機械的に判定できる部分は [tools/check_model_boundaries.py](../tools/check_model_boundaries.py) が判定し、残りは末尾のチェックリストでレビューします。

## クイックリファレンス

```text
新しい GGUF / モデルを動かしたい
│
├─ Q1. `general.architecture` か trunk (層の並び・残差・FFN・正規化) が既存 family と違う?
│     └─ はい → Class A: 独立 family
│                engine/src/<family>/ + 静的ライブラリ strata_<family> + 実行ファイル strata-<family>
│
├─ Q2. trunk は同じで、attention / KV などの計算機構が違う?  (Dense / QSA v2 FP16 / QSA v2 MLA)
│     └─ はい → Class B (Pattern A): 機構ごとに独立 family
│                本当に共通な部品だけを engine/src/<trunk>_common/ に置く
│
├─ Q3. 既存モデルに任意で足す機能?  (Looped Adapter、DFly2、Built-in MTP)
│     └─ はい → Class C: 自己完結したヘッダ / モジュール。無効時はコスト 0、出力 bit 一致
│
└─ どれでもない (重みや量子化が違うだけ) → コードは増やさない。
      `model_family` / `model_variant` の判定と既存 family の guard が通ることだけを確認する
```

| ルール | 一行でいうと | 強制手段 |
| --- | --- | --- |
| [1](#rule-1-モデル判定は一箇所一回矛盾は即失敗) | モデル判定は一箇所で一回。未知・矛盾は GPU 確保前に失敗 | `model_family_test`、registry 検査、レビュー |
| [2](#rule-2-カーネルはモデルを知らない) | CUDA/HIP カーネルはモデル名を知らない | kernels 検査 |
| [3](#rule-3-三層の分離境界-pattern-a) | family は別ディレクトリ・別ライブラリ・別バイナリ | includes 検査、レビュー |
| [4](#rule-4-既存モデルを退行させない) | 既存モデルの hot path に分岐を足さない。共有部の変更は実測 | `tools/check_cuda_spills.py`、実測、レビュー |
| [5](#rule-5-完了の定義) | 完了の定義 (a)〜(e) を全部満たす | PR チェックリスト |
| [6](#rule-6-機械的な強制) | `check_model_boundaries.py` が通る。allowlist は縮むだけ | `tools/check --only model-boundaries`、`tools/test_*.py` |

実行するコマンド (GPU・モデル・ネットワーク不要):

```sh
python3 tools/check_model_boundaries.py                  # 通常の判定。違反があれば exit 1
python3 tools/check_model_boundaries.py --no-allowlist   # 既存の負債も含めて判定
python3 -m unittest discover -s tools -p 'test_check_model_boundaries.py'
python3 tools/check --only model-boundaries
```

## 用語

| 用語 | 意味 |
| --- | --- |
| family | 一つのエンジン実装。`engine/src/<family>/`、`strata_<family>`、`strata-<family>`、名前空間 `strata::<family>` |
| `ModelFamily` | GGUF の `general.architecture` に対応する列挙 ([model_family.hpp](../engine/include/strata/artifact/model_family.hpp)) |
| `ModelVariant` | 同じ architecture の中で attention 機構が違うもの。列挙子の名前は `ModelFamily` の名前で始める (`Qwen35` → `Qwen35Dense`) |
| THE FAMILY SWITCH | `engine/src/program/generate.cpp` の `main()` 冒頭の分岐。family を選ぶ唯一の場所 |
| trunk | attention 機構に依存しない共通部分 (GDN、FFN、正規化、残差、埋め込み、LM head) |

名前の注意: `engine/src/qwen35/` (実行ファイル `strata-q36`) は architecture `qwen35moe` (Qwen3.6-35B-A3B) のエンジンです。GGUF の architecture `qwen35` は Qwen3.8-27B で、`ModelFamily::Qwen35` に対応します。

## Rule 1: モデル判定は一箇所・一回、矛盾は即失敗

- すべてのモデルは **GPU メモリを確保する前に一回だけ** 判定します。判定コードは次の二つのヘッダだけに置きます。
  - [engine/include/strata/artifact/model_family.hpp](../engine/include/strata/artifact/model_family.hpp): `ModelFamily`、`ModelVariant`、`model_family_from_arch`、名前と title
  - [engine/include/strata/artifact/gguf_reader.hpp](../engine/include/strata/artifact/gguf_reader.hpp): `model_family`、`check_architecture`、`classify_model_variant`、`model_variant`
- 判定の根拠は GGUF の metadata と tensor 名の **両方** です。ファイル名、`general.name`、コマンドライン引数から推測してはいけません。
- 未知の architecture、足りないキー、metadata と tensor の矛盾は、`cudaMalloc` より前に理由を出して終了します。既定値で埋めて続行してはいけません。
- `general.architecture` を確認せずに metadata の接頭辞を固定すること (`const std::string p = "qwen35.";`) は **禁止** です。
- 分割 GGUF は `GgufModel::open` で全 shard を開いて判定します。metadata は shard 1 だけ、tensor は別の shard にだけある場合があります。
- THE FAMILY SWITCH と `strata --families` は常に一致させます。`model_variant` の例外を `catch` で握りつぶしてはいけません。

`qwen35` (Qwen3.8-27B) の判定表です。キーと tensor 名は実ファイルの header で確認したものです。

| Variant | metadata | tensor |
| --- | --- | --- |
| `Qwen35Dense` | `qwen35.attention.indexer.*` も `qwen35.attention.mla_kv_lora_rank` も無い | `blk.N.indexer.*` が無く、`blk.N.attn_k.weight` / `attn_v.weight` を持つ |
| `Qwen35Qsa` | `qwen35.attention.indexer.head_count` / `key_length` (> 0) | `blk.N.indexer.{q_proj,k_proj,q_norm,k_norm}.weight`、`k_norm.pre_weight` |
| `Qwen35QsaMla` | 上に加えて `qwen35.attention.mla_kv_lora_rank` > 0 | 上に加えて `blk.N.{attn_kv_a_mqa,attn_k_b,attn_v_b,attn_k_rope}.weight` |

拒否する矛盾:

| 状態 | 理由 |
| --- | --- |
| MLA rank があるのに indexer が無い | MLA は QSA の上でだけ動く |
| MLA rank があるのに MLA tensor が無い | 読み込みの途中で失敗する |
| MLA tensor があるのに rank が無い、または 0 | GQA と誤判定される |
| indexer のキーがあるのに indexer tensor が無い | 読み込みの途中で失敗する |
| 分割 GGUF の一つの shard だけで判定しようとした | Dense と誤判定される |

indexer tensor があってキーが無いファイルは `Qwen35Qsa` です (エンジンがキーの既定値を持ちます)。layer tensor を一つも持たない header だけのファイルはキーで判定します。

**禁止** (導入時点の負債: `engine/src/qsa27b/qsa27b_engine.cu` の `load_model`):

```cpp
const std::string p = "qwen35.";                          // general.architecture を見ていない
auto get_u = [&](const std::string& k, int def) -> int {
    if (const auto* v = meta.get(p + k)) return (int) v->u;
    return def;                                           // 別モデルでも 27B の既定値で続行してしまう
};
m.mla_rank = get_u("attention.mla_kv_lora_rank", 0);
if (m.mla_rank > 0) { m.is_mla = true; }                  // 判定が読み込みの中にあり、以後の全処理に分岐が広がる
```

**準拠** (判定は THE FAMILY SWITCH で一回。移行後の形を示す例です):

```cpp
// engine/src/program/generate.cpp, THE FAMILY SWITCH: GPU に触る前
if (fam == strata::ModelFamily::Qwen35) {
    const strata::GgufModel model = strata::GgufModel::open(argv[i + 1]);   // 全 shard
    const std::string err = strata::check_architecture(model.meta());
    if (!err.empty()) { std::fprintf(stderr, "strata: %s\n", err.c_str()); return 2; }
    switch (strata::model_variant(model)) {                                 // 矛盾は例外。握りつぶさない
#if defined(STRATA_HAVE_QWEN27B)
    case strata::ModelVariant::Qwen35Dense: return strata::qwen27b_dense::run(argc, argv);
#endif
#if defined(STRATA_HAVE_QSA27B)
    case strata::ModelVariant::Qwen35Qsa:   return strata::qsa27b::run(argc, argv);
#endif
    default: std::fprintf(stderr, "strata: this build has no engine for this model\n"); return 2;
    }
}
```

standalone の `strata-<family>` も、同じ `check_architecture` / `model_variant` を自分の入口で呼びます。自分の variant でなければ拒否します。

## Rule 2: カーネルはモデルを知らない

- `__global__` カーネル、`__device__` 関数、`*_kernels.cuh` は、モデルの種類を表す名前を template 引数・関数引数に取ってはいけません。カーネル本体でモデルの種類による分岐もしてはいけません。
- 禁止する名前: `is_dense`、`is_qsa`、`is_mla`、`has_qsa`、`has_mla`、`use_qsa`、`use_mla`、`use_dense`、`is_qwen35`、`is_gigachat`、`ModelFamily`、`ModelVariant`、`model_family`、`model_variant`、その大文字 (`IS_MLA`) と camelCase (`isMla`、`kUseMla`)。`arch`、`family`、`variant` を意味する整数で渡すことも同じ違反です。
- カーネルが表すのは数学的なアルゴリズムと tensor の layout だけです。モデルの選択はホスト側で「どのカーネルを起動するか」で表します。
- layout、形、index を表す名前は正当です: `mla_rank`、`qsa_idx`、`n_qsa`、`n_gdn`、`use_q8`、`krope_q8`、`top_k`、`n_rot`。

**禁止**:

```cuda
template <bool IS_MLA>
__global__ void k_attn(const __half* k, const uint8_t* c_kv, int ctx, bool is_dense) {
    if (IS_MLA)        { /* latent KV */ }
    else if (is_dense) { /* 全 KV */ }
    else               { /* 選ばれた block */ }
}
```

**準拠** (アルゴリズムごとに別カーネル。引数は layout だけ):

```cuda
__global__ void k_gqa_attn(const __half* k, const __half* v, int ctx);
__global__ void k_gqa_block_attn(const __half* k, const __half* v, const int32_t* top_blocks, int n_blocks, int ctx);
__global__ void k_latent_block_attn(const uint8_t* c_kv, int mla_rank, bool use_q8, const int32_t* top_blocks, int n_blocks);
```

検査は template 引数、関数引数、カーネル本体、`*_kernels.cuh` 全体を読みます。コメントと文字列は無視します。allowlist はありません。

## Rule 3: 三層の分離境界 (Pattern A)

### Class A: architecture または trunk が違う

- `engine/src/<family>/`、静的ライブラリ `strata_<family>`、実行ファイル `strata-<family>`、THE FAMILY SWITCH の一行を新しく作ります。
- 既存 family のエンジンは **一行も変更しません**。family をまたぐ `#include` は **0** です。
- 共有してよいのは次だけです。
  - `engine/src/{artifact,core,quant,prefill,kernels,plan,program,spec,ngram,platform,image,split,hip_compat}/`
  - `engine/include/strata/` (ただし他 family の `engine/include/strata/<family>/` は除く)
- 共有ディレクトリは family を include しません。例外は dispatch のための `engine/src/program/` → `engine/include/strata/<family>/engine.hpp` だけです。
- 共有リストにも `*_common` にも当てはまらない `engine/src/` の新しいディレクトリは、自動的に family とみなします。

### Class B: 同じ trunk、違う attention / 計算機構 (Pattern A が標準)

`Qwen3.8-27B Dense`、`Qwen3.8-27B QSA v2 FP16`、`Qwen3.8-27B QSA v2 MLA` がこの例です。

| 置き場所 | 中身 |
| --- | --- |
| `engine/src/<trunk>_common/` (例 `engine/src/qwen35_common/`) | attention に依存しない部品だけ: GDN、FFN、正規化、埋め込み、LM head、重みの読み込み補助 |
| `engine/src/<family>/` (例 `qwen27b_dense`、`qsa27b`) | その機構の attention、KV の確保、prefill / decode のループ、カーネル |
| 実行ファイル (例 `strata-qwen27b`、`strata-qsa27b`) | family ごとに一つ |

- `*_common` は family を include しません。`*_common` の関数に `is_mla` のような引数を足すのは、分離ではなく分岐の移動です。
- 二つの family に同じコードが必要なら、まず「モデル名なしで意味が説明できるか」を確認します。できれば `*_common` へ、できなければ各 family に持たせます。
- `if (is_dense)` / `if (is_mla)` を層ループ、KV 確保、prefill / decode、カーネルに散らすことは **禁止** です。

**禁止** (導入時点の負債: `engine/src/qsa27b/qsa27b_engine.cu`。commit `b29c565` で `is_mla` を含む行は 23 行):

```cpp
if (m->is_mla) {                                   // KV 確保
    mla_c_kv[i] = (uint8_t*) dalloc(...);
} else {
    kc[i] = (__half*) dalloc(...);
}
// ... 層ループの中でもう一度
if (!m->is_mla) { apply(L.wk, kx, T); apply(L.wv, vx, T); k_attn_prep_f16<<<...>>>(...); }
else            { apply(L.w_dkv, mla_c_raw, T); apply(L.w_kr, mla_kr_raw, T); /* ... */ }
```

**準拠** (Pattern A。移行後の形を示す例です):

```cpp
// engine/src/qwen35_common/trunk.cuh          attention を知らない trunk
namespace strata::qwen35_common { void gdn_layer(/* ... */); void ffn_layer(/* ... */); }

// engine/src/qsa27b/qsa27b_engine.cu          FP16 の KV だけを知る
#include "../qwen35_common/trunk.cuh"
kc[i] = (__half*) dalloc(...);

// engine/src/<MLA family>/<MLA family>_engine.cu   latent KV だけを知る
#include "../qwen35_common/trunk.cuh"
mla_c_kv[i] = (uint8_t*) dalloc(...);
```

### Class C: 直交する任意の adapter

- Looped Adapter (`engine/src/qsa27b/looped_adapter.cuh`)、DFly2 (`engine/src/qsa27b/dfly2_drafter.cuh`)、Built-in MTP がこの例です。
- 自己完結したヘッダ / モジュールに置きます。読み込みも、状態も、カーネルもその中です。
- 無効なときは、確保 0 byte、起動カーネル 0、hot path の追加分岐 0 で、出力は baseline と bit 一致です。
- adapter は variant ではありません。`ModelVariant` に足さず、明示的なフラグ (`--loop-adapter`、`--dfly2`) で有効にします。

## Rule 4: 既存モデルを退行させない

- 新しいモデルのために、既存モデルの hot path に条件分岐を足してはいけません。
- 共有部 (`core` / `quant` / `prefill` / `kernels` / `*_common`) を変更したら、影響を受ける **既存モデルごと** に次を実測します。

| 項目 | 合格条件 |
| --- | --- |
| 数値の一致 | logits または層出力の `cos >= 0.9999` |
| greedy decode | 変更前と同じ token 列 |
| register spill | 影響するカーネルの STACK / LOCAL が 0 byte ([tools/check_cuda_spills.py](../tools/check_cuda_spills.py)) |
| 速度 | 同じ GPU、同じ日、同じ入力で変更前後を比較し、各回の値を残す |

- 測っていない項目は「未実施」と書きます ([CONTRIBUTING.md](../.github/CONTRIBUTING.md))。

## Rule 5: 完了の定義

次の (a)〜(e) がそろって完了です。

- **(a)** `model_family.hpp` に登録し、`gguf_reader.hpp` に fail-fast の guard がある。
- **(b)** `engine/tests/core/` に、GPU もモデルも使わない合成 GGUF の unit test がある。受理、拒否、分割 GGUF を含む ([model_family_test.cpp](../engine/tests/core/model_family_test.cpp))。
- **(c)** CMake に登録し、`tools/check_model_boundaries.py` が通る。
- **(d)** `terminal/serve` の config JSON (`exe`、`args`、`cwd`、`tokenizer`、`model_name`) で起動し、既存の config がそのまま動く。
- **(e)** spill 0、parity、既存モデルの非退行を実測した。

実モデルの判定は header だけで確認できます (GPU を使いません)。test target には `-DSTRATA_BUILD_TESTS=ON` の build tree が必要です。

```sh
cd engine
cmake --preset cpu-check -B /tmp/strata-cpu-check
cmake --build /tmp/strata-cpu-check --target model_family_test
/tmp/strata-cpu-check/model_family_test
/tmp/strata-cpu-check/model_family_test --real MODEL.gguf
```

## Rule 6: 機械的な強制

[tools/check_model_boundaries.py](../tools/check_model_boundaries.py) の検査です。

| 検査 | 違反になるもの | allowlist |
| --- | --- | --- |
| includes | family から別 family、共有部や `*_common` から family への `#include`。相対、repo 相対、`<...>`、symlink、`-I` 経由を含む | なし |
| kernels | Rule 2 の名前 | なし |
| registry | `strata-<family>` が THE FAMILY SWITCH に無い、マクロ未定義で dispatch が消えている、`model_family.hpp` の表の不整合、`--families` と switch の不一致 (family を一つ外した build も含む) | `LEGACY_DISPATCH_ALLOWLIST` |

- `LEGACY_DISPATCH_ALLOWLIST` に入れてよいのは、このルールより前からある負債だけです。導入時点では `strata-gigachat4` と `strata-qsa27b` の二つで、どちらも専用バイナリからしか起動できません。
- allowlist は **縮むだけ** です。追加は禁止です。dispatch を配線した項目が残っていると、それ自体が違反になります。
- 検査が見ないもの: ホスト側 (`.cu` の通常関数) の `if (is_mla)`、他 family の実装のコピー、hot path の分岐、数値の一致。これらはレビューで確認します。
- 検査を通すための改名 (`is_mla` → `mode == 2`) は Rule 2 / Rule 3 の違反です。

## PR / レビュー用チェックリスト

PR の本文に貼り、該当しない項目は理由を書きます。

```markdown
### Model addition checklist (docs/MODEL_ADDITION_RULES.md)
Class: A (architecture/trunk) / B (same trunk, other mechanism) / C (optional adapter) / none

- [ ] Rule 1: classified once, before any GPU allocation, in model_family.hpp + gguf_reader.hpp
- [ ] Rule 1: unknown / contradictory GGUFs refused with the reason; no hardcoded metadata prefix without an architecture check
- [ ] Rule 1: THE FAMILY SWITCH and `strata --families` agree; no exception from model_variant swallowed
- [ ] Rule 2: no model identity in kernel template/function parameters or bodies
- [ ] Rule 3: own directory + static library + strata-<family>; zero cross-family #include
- [ ] Rule 3 (B): only attention-agnostic code in <trunk>_common; no is_dense / is_mla branches in loops, KV, prefill, decode
- [ ] Rule 3 (C): disabled = 0 bytes, 0 launches, bit-identical baseline
- [ ] Rule 4: no new branch in an existing model's hot path
- [ ] Rule 4: shared code touched? per affected model: cos >= 0.9999, greedy tokens equal, 0 bytes spill, before/after speed
- [ ] Rule 5: synthetic GGUF test in engine/tests/core; `model_family_test --real` on the real file
- [ ] Rule 5: terminal/serve config JSON starts it; existing configs unchanged
- [ ] Rule 6: `python3 tools/check_model_boundaries.py` passes; LEGACY_DISPATCH_ALLOWLIST not extended

Passed: <command, revision, output>
Failed: <command and failure, or none>
Not run: <check and reason>
```

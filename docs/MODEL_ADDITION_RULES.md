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
│                共通部品だけを engine/src/<trunk>_common/ (例 qwen35_common) と
│                engine/src/<subfamily>_common/ (例 qsa_common) に置く
│
├─ Q3. 既存モデルに任意で足す機能?  (Looped Adapter、DFly2、Built-in MTP)
│     └─ はい → Class C: 自己完結したヘッダ / モジュール。無効時はコスト 0、出力 bit 一致
│                複数 family で使うなら engine/src/adapters/
│
└─ どれでもない (重みや量子化が違うだけ) → コードは増やさない。
      `classify_model` の判定と既存 family の guard が通ることだけを確認する
```

| ルール | 一行でいうと | 強制手段 |
| --- | --- | --- |
| [1](#rule-1-モデル判定は一箇所一回矛盾は即失敗) | モデル判定は一箇所で一回。未知・矛盾・tensor の不足は GPU 確保前に失敗 | `model_family_test`、registry 検査、レビュー |
| [2](#rule-2-カーネルはモデルを知らない) | `__global__` / `__device__` の device コードはモデル名を知らない | kernels 検査、レビュー |
| [3](#rule-3-三層の分離境界-pattern-a) | family は別ディレクトリ・別ライブラリ・別バイナリ | includes 検査、レビュー |
| [4](#rule-4-既存モデルを退行させない) | 既存モデルの hot path に分岐を足さない。共有部の変更は実測 | `tools/check_cuda_spills.py`、実測、レビュー |
| [5](#rule-5-完了の定義) | 完了の定義 (a)〜(e) を全部満たす | PR チェックリスト |
| [6](#rule-6-機械的な強制) | `check_model_boundaries.py` が通る。allowlist は空 | `tools/check --only model-boundaries`、`tools/test_*.py` |

実行するコマンド (GPU・モデル・ネットワーク不要):

```sh
python3 tools/check_model_boundaries.py                  # 通常の判定。違反があれば exit 1
python3 tools/check_model_boundaries.py --no-allowlist   # allowlist を使わない判定。allowlist は空なので結果は同じ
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

名前の注意: `engine/src/qwen35/` (実行ファイル `strata-q36`) は architecture `qwen35moe` (Qwen3.6-35B-A3B) のエンジンです。GGUF の architecture `qwen35` は Qwen3.8-27B で、`ModelFamily::Qwen35` に対応します。ビルドマクロも同じです。

| マクロ | dispatch するもの |
| --- | --- |
| `STRATA_HAVE_QWEN35` | 歴史的な名前。`ModelFamily::Qwen35Moe` (`qwen35moe`) → `strata::qwen35::run`。architecture `qwen35` のことではない |
| `STRATA_HAVE_INKLING2` | `ModelFamily::Inkling2` → `strata::inkling2::run` |
| `STRATA_HAVE_QWEN27B_DENSE` | `ModelVariant::Qwen35Dense` → `strata::qwen27b_dense::run` |
| `STRATA_HAVE_QSA27B` | `ModelVariant::Qwen35Qsa` (と暫定で `Qwen35QsaMla`) → `strata::qsa27b::run` |
| `STRATA_HAVE_GIGACHAT4` | `ModelFamily::GigaChat4` → `strata::gigachat4::run` |

## Rule 1: モデル判定は一箇所・一回、矛盾は即失敗

- すべてのモデルは **GPU メモリを確保する前に一回だけ** 判定します。判定コードは次の二つのヘッダだけに置きます。
  - [engine/include/strata/artifact/model_family.hpp](../engine/include/strata/artifact/model_family.hpp): `ModelFamily`、`ModelVariant`、`model_family_from_arch`、名前と title
  - [engine/include/strata/artifact/gguf_reader.hpp](../engine/include/strata/artifact/gguf_reader.hpp): `classify_model` (入口)、`model_family`、`check_architecture`、`model_variant`
- 判定の根拠は GGUF の metadata と tensor 名の **両方** です。ファイル名、`general.name`、コマンドライン引数から推測してはいけません。
- 未知の architecture、足りない必須キー、metadata と tensor の矛盾は、`cudaMalloc` より前に理由を出して終了します。必須キーを既定値で埋めて続行してはいけません。
- キーが無いことに意味があるのは次の一つだけです: `qwen35.nextn_predict_layers` と `gigachat4.nextn_predict_layers` が無ければ **0** (MTP block なし)。llama.cpp の converter は `--no-mtp` でこのキーを書きません。エンジンの既定値も **0** です (`qsa27b`、`qwen27b_dense`、`gigachat4`)。この二つの architecture 以外には当てはまりません。たとえば `qwen35moe` では `nextn_predict_layers` は **必須** のキーで、無ければ拒否します。
- `general.architecture` を確認せずに metadata の接頭辞を固定すること (`const std::string p = "qwen35.";`) は **禁止** です。
- 分割 GGUF は全 shard を開いて判定します (`classify_model` がそうします)。metadata は shard 1 だけ、tensor は別の shard にだけある場合があります。
- THE FAMILY SWITCH と `strata --families` は、`STRATA_HAVE_*` のどの組み合わせでも一致させます。
- 判定のエラーを捨ててはいけません。`classify_model` / `model_variant` は例外を投げず、答えと `err` を返します。空の `catch`、使われない戻り値、`Refused` で `return 2` しない switch は検査で失敗します。

`classify_model(path, family, variant, err)` の答えは三つです。

| 答え | 意味 | 呼ぶ側 |
| --- | --- | --- |
| `ModelCheck::Identified` | `family` と `variant` が決まった | dispatch する |
| `ModelCheck::Unreadable` | 開けない、または GGUF ではない (pack フォルダなど) | 今までどおり、option の検査が報告する |
| `ModelCheck::Refused` | GGUF だが動かしてはいけない。未知の architecture、壊れた header、足りない shard、guard の不合格、variant として不完全 | `strata: <err>` を stderr に出して `return 2` |

`qwen35` (Qwen3.8-27B) の判定表です。キーと tensor 名は実ファイルの header で確認したものです。N は trunk の full attention 層 (`(N + 1) % full_attention_interval == 0`、`N < block_count - nextn_predict_layers`) の **すべて** です。

| Variant | metadata (必須) | 各 N の tensor (必須) |
| --- | --- | --- |
| `Qwen35Dense` | なし | `blk.N.{attn_k,attn_v}.weight` |
| `Qwen35Qsa` | `qwen35.attention.indexer.{head_count,key_length,top_k}` がすべて > 0 | 上の 2 つと `blk.N.indexer.{q_proj,k_proj,q_norm,k_norm}.weight`、`blk.N.indexer.k_norm.pre_weight` |
| `Qwen35QsaMla` | indexer の 3 つと `qwen35.attention.mla_kv_lora_rank` > 0 | indexer の 5 つと `blk.N.{attn_kv_a_mqa,attn_k_b,attn_v_b,attn_k_rope}.weight`。`attn_k` / `attn_v` は **無い** |

機構のキーか tensor が一つでもあれば、その variant とみなし、その variant の **全部** を要求します。indexer のキーに既定値はありません。キーが無い indexer tensor は拒否します。MTP block (`blk.64`) はどの variant でも普通の `attn_k` / `attn_v` を持ちます。

拒否するもの:

| 状態 | 例 |
| --- | --- |
| 必須の tensor やキーが一つでも足りない | MTP だけの sidecar (`blk.64` のみ)、一部の層だけの indexer、`indexer.top_k` が無い |
| 同じ層に MLA と `attn_k` / `attn_v` が両方ある、または層ごとに混在 | `blk.7.attn_k.weight` と `blk.7.attn_kv_a_mqa.weight` |
| 表に無い indexer / MLA tensor がどこかにある | `blk.3.indexer.bogus`、`blk.64.indexer.q_proj.weight`、GDN 層の indexer |
| MLA tensor があるのに rank が無い、または rank があるのに indexer が無い | MLA は QSA の上でだけ動く |
| 層の分け方が合わない | 65 block で `nextn_predict_layers` が無い、`recurrent_layers` が interval と違う |
| layer tensor が無い、分割 GGUF の一つの shard だけ | metadata だけのファイル |

この判定が数えるのは、variant を分ける attention の tensor だけです。trunk の残りの tensor (GDN、FFN、正規化、head、MTP block) は数えません。

**エンジンは、最初の `cudaMalloc` より前に**、読み込む tensor を **すべて** 確認しなければなりません。確認するのは、名前があること、形、型がそのエンジンで読めること、データがファイルの中に収まることです。一つでも不合格なら、その tensor 名と理由を出して終了します (`exit 2`)。読み込みの途中で `exit(1)` してはいけません。確認と読み込みは同じ走査で書きます。別々に書くと、確認していない tensor を読み込むことになるからです。

| エンジン | 走査 |
| --- | --- |
| `qsa27b`、`qwen27b_dense` | `WeightVisitor` ([qwen35_model.hpp](../engine/src/qwen35_common/qwen35_model.hpp))。`TrunkModel::load` が一回目は確認だけ、二回目に読み込む |
| `gigachat4` | `load_tensors`。`Model::checking` が立っている一回目は確認だけ |

**禁止** (導入時点の `engine/src/qsa27b/qsa27b_engine.cu` の `load_model`。Stage 2 で解消しました):

```cpp
const std::string p = "qwen35.";                          // general.architecture を見ていない
auto get_u = [&](const std::string& k, int def) -> int {
    if (const auto* v = meta.get(p + k)) return (int) v->u;
    return def;                                           // 別モデルでも 27B の既定値で続行してしまう
};
m.mla_rank = get_u("attention.mla_kv_lora_rank", 0);
if (m.mla_rank > 0) { m.is_mla = true; }                  // 判定が読み込みの中にあり、以後の全処理に分岐が広がる
```

**準拠** (判定は THE FAMILY SWITCH で一回。`tools/test_check_model_boundaries.py` がこのコードを検査に通します):

```cpp
// engine/src/program/generate.cpp: THE FAMILY SWITCH (GPU に触る前)
for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--native") != 0 && std::strcmp(argv[i], "--model") != 0) continue;
    strata::ModelFamily fam;
    strata::ModelVariant variant;
    std::string err;
    if (strata::classify_model(argv[i + 1], fam, variant, err) == strata::ModelCheck::Refused) {
        std::fprintf(stderr, "strata: %s\n", err.c_str());
        return 2;
    }
#if defined(STRATA_HAVE_QWEN35)   // qwen35moe
    if (fam == strata::ModelFamily::Qwen35Moe) return strata::qwen35::run(argc, argv);
#endif
#if defined(STRATA_HAVE_INKLING2)
    if (fam == strata::ModelFamily::Inkling2) return strata::inkling2::run(argc, argv);
#endif
#if defined(STRATA_HAVE_GIGACHAT4)
    if (fam == strata::ModelFamily::GigaChat4) return strata::gigachat4::run(argc, argv);
#endif
#if defined(STRATA_HAVE_QWEN27B_DENSE)
    if (variant == strata::ModelVariant::Qwen35Dense) return strata::qwen27b_dense::run(argc, argv);
#endif
#if defined(STRATA_HAVE_QSA27B)
    if (variant == strata::ModelVariant::Qwen35Qsa || variant == strata::ModelVariant::Qwen35QsaMla)
        return strata::qsa27b::run(argc, argv);
#endif
    if (fam == strata::ModelFamily::Qwen35 || fam == strata::ModelFamily::GigaChat4) {
        std::fprintf(stderr, "strata: this build has no engine for %s\n", argv[i + 1]);
        return 2;
    }
    break;
}
```

- dispatch の条件は `==` か `case` で書きます。`!=`、否定、`else` だけの分岐、`default:` からの dispatch は検査で失敗します。
- dispatch した family の `ModelVariant` は、すべてどれかのエンジンに割り当てます。
- `ModelVariant` で dispatch する switch は、その場で `classify_model` を呼びます。
- エンジンを選ぶのは THE FAMILY SWITCH だけです。`generate.cpp` の他の場所で `<family>::run` を呼ぶこと、`using` や名前空間の別名で family を隠すことは検査で失敗します。
- エンジンは `--model` と同じ意味で `--native` を受け取ります。switch は両方を見て、`argv` をそのまま渡すからです。
- standalone の `strata-<family>` も、自分の入口で `classify_model` を呼びます。自分の variant でなければ拒否します。

## Rule 2: カーネルはモデルを知らない

- device コードは、モデルの種類を表す名前を template 引数・関数引数に取ってはいけません。本体や、その `#if` で分岐してもいけません。
- device コードとは、`__global__` カーネル、`__device__` 関数、そのどちらかに展開されるマクロ (`STRATA_HD`、`FNX_HD` など) が付いた関数、`*_kernels.cuh` の全体です。

| 検査する名前 | 例 |
| --- | --- |
| 語幹 `is_` / `has_` / `use_` + `dense` / `qsa` / `mla` / `qwen…` / `gigachat…` / `inkling…`。名前の途中でも、camelCase でも、大文字でも | `is_dense`、`is_qsa`、`is_mla`、`has_qsa`、`has_mla`、`use_qsa`、`use_mla`、`use_dense`、`is_qwen35`、`is_gigachat`、`is_mla_layer`、`kUseMla`、`STRATA_IS_MLA` |
| 型と識別子 | `ModelFamily`、`ModelVariant`、`model_family`、`model_variant`、`model_arch`、`model_kind`、`model_type`、`model_id`、`family`、`arch` |
| フラグとしての `mla` / `dense` / `qsa` (`bool`・整数の宣言、`if` / `while` / `?:` の条件) | `template <bool MLA>`、`bool dense`、`if constexpr (kMla)` |
| device コードがあるファイルの `#if` / `#ifdef` | `#if STRATA_IS_MLA`、`#ifdef IS_DENSE`、`#if MLA` |

- `variant` だけの名前は機械検査しません。カーネル自身の実装の選択にも使う語だからです (`engine/src/kernels/cuda/dflash2.cu` の `attn_part_kernel` の bench 用引数)。`variant` や `mode` がモデルを意味するなら違反で、レビューで確認します。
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

検査は template 引数、関数引数、本体の終わりまで、マクロの定義、`#if` の条件を読みます。コメントと文字列は無視します。allowlist はありません。ホスト関数の引数と本体は対象外です (`*_kernels.cuh` の中を除く)。

## Rule 3: 三層の分離境界 (Pattern A)

### Class A: architecture または trunk が違う

- `engine/src/<family>/`、静的ライブラリ `strata_<family>`、実行ファイル `strata-<family>`、THE FAMILY SWITCH の一行を新しく作ります。
- 既存 family のエンジンは **一行も変更しません**。family をまたぐ `#include` は **0** です。
- 共有してよいのは次だけです。
  - `engine/src/{artifact,core,quant,prefill,kernels,plan,spec,ngram,platform,image,split,hip_compat}/`
  - `engine/src/adapters/` (Class C)、`engine/src/*_common/` (Class B)
  - `engine/include/` (ただし他 family の `engine/include/strata/<family>/` は除く)
- 共有コードは family を include しません。`engine/src/` や `engine/include/` の直下に置いたファイルも共有コードです。拡張子は問いません (`.ipp`、`.def`、`.inc` も読みます)。
- `engine/src/program/` は dispatcher です。例外として `engine/include/strata/<family>/` の公開ヘッダを include できます。その代わり、`engine/src/program/` の外からは **誰も** include できません。
- 共有リストにも `*_common` にも当てはまらない `engine/src/` の新しいディレクトリは、自動的に family とみなします。
- 新しい family は `tools/check_model_boundaries.py` の `FAMILY_MODELS` に、動かす `ModelFamily` / `ModelVariant` を一行で書きます。switch はそれ以外へ dispatch できません。

### Class B: 同じ trunk、違う attention / 計算機構 (Pattern A が標準)

`Qwen3.8-27B Dense`、`Qwen3.8-27B QSA v2 FP16`、`Qwen3.8-27B QSA v2 MLA` がこの例です。

| 置き場所 | 中身 |
| --- | --- |
| `engine/src/<trunk>_common/` (例 `engine/src/qwen35_common/`) | attention に依存しない部品だけ: GDN、FFN、正規化、埋め込み、LM head、重みの読み込み補助 |
| `engine/src/<subfamily>_common/` (例 `engine/src/qsa_common/`) | 一部の family だけが共有する部品。例: `qsa27b` と将来の `qsa27b_mla` が共有する indexer と block 選択のカーネル |
| `engine/src/<family>/` (例 `qwen27b_dense`、`qsa27b`) | その機構の attention、KV の確保、prefill / decode のループ、カーネル |
| 実行ファイル (例 `strata-qwen27b`、`strata-qsa27b`) | family ごとに一つ |

- `*_common` は family を include しません。`*_common` の関数に `is_mla` のような引数を足すのは、分離ではなく分岐の移動です。
- 二つの family に同じコードが必要なら、まず「モデル名なしで意味が説明できるか」を確認します。できれば `*_common` へ、できなければ各 family に持たせます。
- `if (is_dense)` / `if (is_mla)` を層ループ、KV 確保、prefill / decode、カーネルに散らすことは **禁止** です。

**禁止** (commit `b29c565` の `engine/src/qsa27b/qsa27b_engine.cu`。`is_mla` を含む行は 23 行でした):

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

**準拠** (Pattern A):

```cpp
// engine/src/qwen35_common/qwen35_trunk.hpp    attention を知らない trunk。family は hook を実装する
class TrunkEngine {
    virtual bool attn_init(int n_slots) = 0;
    virtual void attn_forward(const Layer& L, const ForwardArgs& a, int slot, LayerPatch* patch) = 0;
};

// engine/src/qwen27b_dense/qwen27b_engine.cu   連続した FP16 の KV だけを知る
class Engine : public TrunkEngine { bool attn_init(int n_slots) override { kc.push_back((__half*) dalloc(...)); /* ... */ } };

// engine/src/qsa27b_mla/qsa27b_mla_engine.cu   (後続の作業) latent KV だけを知る
#include "../qwen35_common/qwen35_trunk.hpp"
#include "../qsa_common/indexer_kernels.cuh"
class Engine : public TrunkEngine { bool attn_init(int n_slots) override { mla_c_kv.push_back((uint8_t*) dalloc(...)); /* ... */ } };
```

- `*_common` と `engine/src/adapters/` の **device コードは一度だけ compile します**。kernel を持つ `.cu` は静的ライブラリ (`strata_qwen35_common`、`strata_qwen35_adapters`) に一つだけ置き、family の翻訳単位は host の関数 (`qwen35_ops.hpp`、`TrunkEngine`) から起動します。kernel を定義したヘッダを二つの family が include すると、`strata` に両方を link したとき、kernel の host stub が二重定義になります。

#### Stage 2 の範囲 (決定事項)

| 対象 | Stage 2 の結果 |
| --- | --- |
| `strata-qwen27b` (`engine/src/qwen27b_dense/`) | `Qwen35Dense` を担当する。`strata-qsa27b` から完全に分かれ、`engine/src/qwen35_common/` と `engine/src/adapters/` だけを使う |
| `strata-qsa27b` (`engine/src/qsa27b/`) | `Qwen35Qsa` を担当する。以前からある `Qwen35QsaMla` の互換は **暫定で** 残す |
| `qsa27b_mla` (`strata-qsa27b-mla`) | Stage 2 では作らない。後続の作業で `engine/src/qsa_common/` と一緒に分ける |

- 暫定期間中、`engine/src/qsa27b/` に新しい `is_mla` を **一つも** 足してはいけません。数えるのは **`engine/src/qsa27b/` のディレクトリ全体で `is_mla` を含む行の合計** で (`grep -rc is_mla engine/src/qsa27b/` の和)、一つのファイルの行数ではありません。`<= 23` (導入時点の数) で、減るだけです。Stage 2 で 13 になり、検査の上限 (`FLAG_LINES`) も 13 です。
- `*_common` と `engine/src/adapters/` に `is_mla` / `IS_MLA` を持ち込んではいけません。コメントも含めて **0** です (`is_dense`、`is_qsa` も同じ)。
- この二つは `check_model_boundaries.py` の flags 検査が判定します。分岐そのもの (ホスト側の `if`) の良し悪しはレビューで確認します。

### Class C: 直交する任意の adapter

- Looped Adapter、DFly2、Built-in MTP がこの例です。
- 自己完結したヘッダ / モジュールに置きます。読み込みも、状態も、カーネルもその中です。
- 一つの family だけが使うなら、その family のディレクトリに置きます。複数の variant や family が使うなら `engine/src/adapters/` に置きます。
- `engine/src/adapters/` が include できるのは `engine/src/{adapters,core,kernels}/`、`engine/src/*_common/`、`engine/include/` (family の公開ヘッダを除く) だけです。family のファイルは **include できません**。
- adapter が必要とする trunk のカーネルは `<trunk>_common/` に置きます。adapter は attention 専用のヘッダに依存しません。attention に触れる必要があるときは、adapter が interface を定義し、family が実装します。

| adapter | interface | 実装するもの |
| --- | --- | --- |
| Looped ([looped_adapter.cuh](../engine/src/adapters/looped_adapter.cuh)) | `PassPlan` (追加の pass と state slot)、`LayerPatch` (projection への加算) | adapter が実装し、trunk が呼ぶ。attention からは KV slot の番号と `LayerPatch` だけが見える |
| DFly2 ([dfly2_drafter.cuh](../engine/src/adapters/dfly2_drafter.cuh)) | `DFly2Context` (drafter が読む target の context) | `qsa27b` が FP16 の KV と latent KV の二つを実装する |
| Built-in MTP (`blk.64`) | なし | 普通の GQA attention なので `engine/src/qwen35_common/` にある |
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
| includes | family から別 family、共有コード・`*_common`・`adapters` から family、dispatcher の外から `engine/src/program/`、`adapters` から許可外への `#include`。相対、repo 相対、`<...>`、symlink、`-I` 経由、任意の拡張子、`engine/src` の外を経由したものを含む | なし |
| kernels | Rule 2 の表の名前 | なし |
| flags | `*_common` と `engine/src/adapters/` の `is_mla` / `is_dense` / `is_qsa` (コメントを含む)、`FLAG_LINES` の上限を超える `engine/src/qsa27b/` の `is_mla` の行 | なし |
| registry: 登録 | `model_family.hpp` の表の不整合、`FAMILY_MODELS` に無い family、知らない `strata-*` 実行ファイル | なし |
| registry: dispatch | `!=`・否定・`else`・`default:` からの dispatch、`FAMILY_MODELS` と違う family / variant / 名前空間、どのエンジンにも割り当てられていない variant、マクロが無くて compile されない dispatch、`classify_model` を呼ばない `ModelVariant` の dispatch、THE FAMILY SWITCH の外の `<family>::run`、family を隠す `using` | なし |
| registry: `--families` | `STRATA_HAVE_*` の全組み合わせのどれかで、`--families` と switch が違う | なし |
| registry: エラー | `classify_model` / `model_variant` を囲む、エラーを返さない `catch`、使われない戻り値、`Refused` で `return 2` しない switch | なし |
| registry: 未配線 | `strata-<family>` の dispatch が **まったく無い** | `LEGACY_DISPATCH_ALLOWLIST` (空) |

- `LEGACY_DISPATCH_ALLOWLIST` は **空** です。導入時点の負債 (`strata-gigachat4` と `strata-qsa27b`) は Stage 2 で配線しました。
- 二度と足しません。空であることを `tools/test_check_model_boundaries.py` が確認します。dispatch を配線した項目、存在しない実行ファイルの項目は、それ自体が違反です。壊れた dispatch は allowlist では隠れません。
- 検査を通すための改名 (`is_mla` → `mode == 2`) は Rule 2 / Rule 3 の違反です。

機械では検査せず、レビューで確認するもの:

| ルール | レビューで確認すること |
| --- | --- |
| 1 | `gguf_reader.hpp` の外での判定、`"qwen35."` のような固定の接頭辞、エンジンが確保の前に guard を呼んでいること |
| 2 | モデルを意味する `variant` / `mode` などの中立な名前 |
| 3 | ホストコードの `if (is_mla)` (層ループ、KV 確保、prefill / decode。行数は flags 検査)、family 間のコードのコピー、CMake のリンクと source の共有、adapter が無効なときのコスト 0 |
| 4 | 既存モデルの hot path の分岐、parity、spill、速度 |
| 5 | `terminal/serve` の config、実モデルでの確認 |

## PR / レビュー用チェックリスト

PR の本文に貼り、該当しない項目は理由を書きます。

```markdown
### Model addition checklist (docs/MODEL_ADDITION_RULES.md)
Class: A (architecture/trunk) / B (same trunk, other mechanism) / C (optional adapter) / none

- [ ] Rule 1: classified once, before any GPU allocation, in model_family.hpp + gguf_reader.hpp
- [ ] Rule 1: unknown / contradictory GGUFs refused with the reason; no hardcoded metadata prefix without an architecture check
- [ ] Rule 1: THE FAMILY SWITCH and `strata --families` agree; classify_model's Refused returns 2, no error swallowed
- [ ] Rule 1: the engine accepts --native as --model; an absent nextn_predict_layers is 0 (qwen35, gigachat4 only)
- [ ] Rule 1: every tensor the engine loads is checked (name, shape, type, inside the file) before the first cudaMalloc; exit 2
- [ ] Rule 2: no model identity in __global__ / __device__ template or function parameters, bodies or #if conditions
- [ ] Rule 3: own directory + static library + strata-<family>; zero cross-family #include
- [ ] Rule 3 (B): only attention-agnostic code in <trunk>_common; no new is_dense / is_mla branch in loops, KV, prefill, decode
- [ ] Rule 3 (C): disabled = 0 bytes, 0 launches, bit-identical baseline; shared by families = engine/src/adapters
- [ ] Rule 4: no new branch in an existing model's hot path
- [ ] Rule 4: shared code touched? per affected model: cos >= 0.9999, greedy tokens equal, 0 bytes spill, before/after speed
- [ ] Rule 5: synthetic GGUF test in engine/tests/core; `model_family_test --real` on the real file
- [ ] Rule 5: terminal/serve config JSON starts it; existing configs unchanged
- [ ] Rule 6: `python3 tools/check_model_boundaries.py` passes; LEGACY_DISPATCH_ALLOWLIST is empty, FLAG_LINES not raised

Passed: <command, revision, output>
Failed: <command and failure, or none>
Not run: <check and reason>
```

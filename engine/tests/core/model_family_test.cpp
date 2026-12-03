// tests/core/model_family_test.cpp - the model families (NEW-MODELS-PLAN.md T0) on synthetic GGUFs: no model, no GPU.
//
//   * the architecture guard accepts qwen4exp and qwen35moe and refuses anything else; the engine's guard refuses
//     qwen35moe with "not ... yet" (no engine path for Qwen3.6 before T1);
//   * geometry_from_gguf reads Qwen3.6-35B-A3B's real metadata values (hidden 2048, 40 + 1 MTP layers, 32 GDN V
//     heads, conv 8192, no hyper-connections, no indexer) and Flash-Next's as exactly the compiled defaults;
//   * the layout tables, on tiny files of either family: a complete file passes, a wrong shape, a missing tensor
//     and (qwen35moe) a tensor the table does not name are refused, naming the tensor;
//   * gigachat4 and qwen35 (docs/MODEL_ADDITION_RULES.md, rule 1): recognised, guarded by their own keys, refused by the
//     paths that do not run them; qwen35's variants (Dense, QSA, QSA-MLA) from the keys and tensor names of the real
//     files, in one file and over shards; a file that is not the whole of one variant refused with the reason;
//     classify_model: a path to an identity, without an exception.
//
// `model_family_test --real SHARD`: the same view of a real model (headers only): family and variant, geometry, the
// kernels' verdict and the layout check over every shard.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-model-family-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;
const uint32_t F32 = 0;

struct Dims {
    uint64_t block_count, embd, heads, heads_kv, key_len, experts, used, ff, ff_sh, conv, state, groups, v_heads,
        inner, interval, nextn, hc, hc_lr, idx_heads, idx_key;
};
// Qwen3.6-35B-A3B (unsloth/Qwen3.6-35B-A3B-MTP-GGUF, every quant) and Qwen3.8-Flash-Next, as their files say
const Dims kQwen36 = {41, 2048, 16, 2, 256, 256, 8, 512, 512, 4, 128, 16, 32, 4096, 4, 1, 0, 0, 0, 0};
const Dims kFlashNext = {48, 2560, 24, 2, 256, 512, 10, 640, 640, 4, 128, 16, 48, 6144, 4, 0, 4, 320, 4, 128};
// tiny models of each family for the layout checks (every tensor F32, a few KB)
const Dims kTiny36 = {5, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 1, 0, 0, 0, 0};
const Dims kTinyFlash = {8, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 0, 2, 8, 2, 8};

std::vector<Kv> metadata(const char* arch, const Dims& d, uint64_t vocab) {
    const std::string p = std::string(arch) + ".";
    std::vector<Kv> kv = {fixture::str("general.architecture", arch),
                          fixture::u32(p + "block_count", d.block_count),
                          fixture::u32(p + "embedding_length", d.embd),
                          fixture::u32(p + "attention.head_count", d.heads),
                          fixture::u32(p + "attention.head_count_kv", d.heads_kv),
                          fixture::u32(p + "attention.key_length", d.key_len),
                          fixture::u32(p + "attention.value_length", d.key_len),
                          fixture::u32(p + "expert_count", d.experts),
                          fixture::u32(p + "expert_used_count", d.used),
                          fixture::u32(p + "expert_feed_forward_length", d.ff),
                          fixture::u32(p + "expert_shared_feed_forward_length", d.ff_sh),
                          fixture::u32(p + "ssm.conv_kernel", d.conv),
                          fixture::u32(p + "ssm.state_size", d.state),
                          fixture::u32(p + "ssm.group_count", d.groups),
                          fixture::u32(p + "ssm.time_step_rank", d.v_heads),
                          fixture::u32(p + "ssm.inner_size", d.inner),
                          fixture::u32(p + "full_attention_interval", d.interval)};
    if (std::string(arch) == "qwen35moe") {
        kv.push_back(fixture::u32(p + "nextn_predict_layers", d.nextn));
    } else {
        kv.push_back(fixture::u32(p + "hyper_connection.count", d.hc));
        kv.push_back(fixture::u32(p + "hyper_connection.low_rank", d.hc_lr));
        kv.push_back(fixture::u32(p + "attention.indexer.head_count", d.idx_heads));
        kv.push_back(fixture::u32(p + "attention.indexer.key_length", d.idx_key));
    }
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(fixture::str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

/// The tensors the layout table of `g` names, as F32 fixtures.
std::vector<Tensor> tensors_of(const strata::core::ModelGeometry& g) {
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        std::vector<uint64_t> s(shape.begin(), shape.end());
        ts.push_back({name, s, F32, seed++});
    };
    for (const auto& w : strata::core::global_tensors(g)) add(w.name, w.shape);
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const auto& w : strata::core::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, w.shape);
    return ts;
}

bool geometry_of(const fs::path& p, strata::core::ModelGeometry& g, int64_t& k, std::string& err) {
    const strata::GgufFile f(p.string());
    return strata::core::geometry_from_gguf(f, g, k, err);
}

std::string layout_error(const fs::path& dir, const char* arch, const Dims& d, uint64_t vocab,
                         void (*mutate)(std::vector<Tensor>&)) {
    const fs::path meta = dir / "meta.gguf";
    fixture::write(meta, metadata(arch, d, vocab), {});
    strata::core::ModelGeometry g;
    int64_t k = 0;
    std::string err;
    if (std::string(arch) == "qwen35moe") {
        if (!geometry_of(meta, g, k, err)) return "geometry: " + err;
    } else {
        // the qwen4exp guard pins Flash-Next's own block count and widths, so the tiny model's geometry is set here
        g.n_layers = (int64_t) d.block_count;
        g.n_embd = (int64_t) d.embd;
        g.n_head = (int64_t) d.heads;
        g.n_head_kv = (int64_t) d.heads_kv;
        g.head_dim = (int64_t) d.key_len;
        g.n_expert = (int64_t) d.experts;
        g.n_ff = (int64_t) d.ff;
        g.n_ff_shexp = (int64_t) d.ff_sh;
        g.ssm_d_conv = (int64_t) d.conv;
        g.ssm_state_size = (int64_t) d.state;
        g.ssm_k_heads = (int64_t) d.groups;
        g.ssm_v_heads = (int64_t) d.v_heads;
        g.ssm_value_dim = (int64_t) d.inner;
        g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
        g.hc = (int64_t) d.hc;
        g.hc_lr = (int64_t) d.hc_lr;
        g.idx_q_heads = (int64_t) d.idx_heads;
        g.idx_key_dim = (int64_t) d.idx_key;
        g.n_vocab = (int64_t) vocab;
    }
    std::vector<Tensor> ts = tensors_of(g);
    if (mutate) mutate(ts);
    const fs::path model = dir / (std::string(arch) + "-tiny.gguf");
    fixture::write(model, metadata(arch, d, vocab), ts);
    const strata::GgufModel m({model.string()});
    size_t n = 0;
    if (!strata::core::check_gguf_layout(m, g, err, &n)) return err;
    return {};
}

// ---- the families with engines of their own.  Keys and values as the real files say: Qwen3.8-27B-UD-Q4_K_M (dense),
// its QSA v2 transplant and the QSA-MLA one; GigaChat4-37B-A4B-Q4_K_M.
std::vector<Kv> qwen35_metadata() {
    const std::string p = "qwen35.";
    return {fixture::str("general.architecture", "qwen35"),
            fixture::u32(p + "block_count", 65),
            fixture::u32(p + "embedding_length", 5120),
            fixture::u32(p + "feed_forward_length", 17408),
            fixture::u32(p + "attention.head_count", 24),
            fixture::u32(p + "attention.head_count_kv", 4),
            fixture::f32(p + "rope.freq_base", 1e7f),
            fixture::f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            fixture::u32(p + "attention.key_length", 256),
            fixture::u32(p + "attention.value_length", 256),
            fixture::u32(p + "nextn_predict_layers", 1),
            fixture::u32(p + "ssm.conv_kernel", 4),
            fixture::u32(p + "ssm.state_size", 128),
            fixture::u32(p + "ssm.group_count", 16),
            fixture::u32(p + "ssm.time_step_rank", 48),
            fixture::u32(p + "ssm.inner_size", 6144),
            fixture::u32(p + "full_attention_interval", 4),
            fixture::u32(p + "rope.dimension_count", 64)};
}
std::vector<Kv> with_indexer(std::vector<Kv> kv) {
    kv.push_back(fixture::u32("qwen35.attention.indexer.head_count", 4));
    kv.push_back(fixture::u32("qwen35.attention.indexer.key_length", 128));
    kv.push_back(fixture::u32("qwen35.attention.indexer.top_k", 2048));
    return kv;
}
std::vector<Kv> with_mla(std::vector<Kv> kv, uint64_t rank = 512) {
    kv.push_back(fixture::u32("qwen35.attention.mla_kv_lora_rank", rank));
    kv.push_back(fixture::u32("qwen35.attention.mla_num_rope_heads", 4));
    return kv;
}
std::vector<Kv> gigachat4_metadata() {
    const std::string p = "gigachat4.";
    std::vector<Kv> kv = {fixture::str("general.architecture", "gigachat4")};
    const std::vector<std::pair<const char*, uint64_t>> keys = {
        {"block_count", 33}, {"nextn_predict_layers", 1}, {"embedding_length", 2560}, {"attention.head_count", 32},
        {"attention.head_count_kv", 1}, {"attention.q_lora_rank", 1536}, {"attention.kv_lora_rank", 512},
        {"attention.key_length_mla", 192}, {"attention.value_length_mla", 128}, {"rope.dimension_count", 64},
        {"leading_dense_block_count", 1}, {"expert_count", 192}, {"expert_used_count", 8},
        {"expert_feed_forward_length", 768}, {"expert_shared_feed_forward_length", 768}, {"norm_gate_rank", 16},
        {"vocab_size", 128256}, {"ssm.conv_kernel", 4}, {"ssm.state_size", 128}, {"ssm.group_count", 16},
        {"ssm.time_step_rank", 32}, {"ssm.inner_size", 4096}, {"attention.indexer.head_count", 64},
        {"attention.indexer.key_length", 128}, {"attention.indexer.top_k", 2048}};
    for (const auto& k : keys) kv.push_back(fixture::u32(p + k.first, k.second));
    return kv;
}
std::vector<Kv> without(std::vector<Kv> kv, const std::string& key) {
    for (auto it = kv.begin(); it != kv.end(); ++it)
        if (it->key == key) { kv.erase(it); break; }
    return kv;
}
std::vector<Kv> set(std::vector<Kv> kv, const Kv& v) {
    kv = without(std::move(kv), v.key);
    kv.push_back(v);
    return kv;
}

// ---- the tensors of a qwen35 file by name, as the real files have them: 64 layers, full attention on 3, 7, .. 63, and
// the MTP block 64, which keeps attn_k / attn_v in every variant.
using Names = std::set<std::string>;
const char* const kPlainKv[] = {"attn_k.weight", "attn_v.weight"};
const char* const kIndexer[] = {"indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight",
                                "indexer.k_norm.pre_weight", "indexer.k_norm.weight"};
const char* const kMla[] = {"attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight", "attn_k_rope.weight"};
Names trunk_names(int layers = 64, bool mtp = true) {
    Names n = {"token_embd.weight", "output.weight", "output_norm.weight"};
    for (int l = 0; l < layers; ++l)
        n.insert("blk." + std::to_string(l) + ((l + 1) % 4 ? ".attn_qkv.weight" : ".attn_q.weight"));
    if (mtp)
        for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "nextn.eh_proj.weight"})
            n.insert("blk." + std::to_string(layers) + "." + s);
    return n;
}
template <size_t N>
void add_attn(Names& n, const char* const (&suffixes)[N], int layers = 64) {
    for (int l = 3; l < layers; l += 4)
        for (const char* s : suffixes) n.insert("blk." + std::to_string(l) + "." + s);
}
Names dense_names(int layers = 64, bool mtp = true) {
    Names n = trunk_names(layers, mtp);
    add_attn(n, kPlainKv, layers);
    return n;
}
Names qsa_names(int layers = 64, bool mtp = true) {
    Names n = dense_names(layers, mtp);
    add_attn(n, kIndexer, layers);
    return n;
}
Names mla_names(int layers = 64, bool mtp = true) {
    Names n = trunk_names(layers, mtp);
    add_attn(n, kIndexer, layers);
    add_attn(n, kMla, layers);
    return n;
}
Names plus(Names n, std::initializer_list<const char*> more) {
    n.insert(more.begin(), more.end());
    return n;
}
Names less(Names n, const std::string& one) {
    n.erase(one);
    return n;
}
std::vector<Tensor> tensors(const Names& names) {
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    for (const auto& n : names) ts.push_back({n, {8, 2}, F32, seed++});
    return ts;
}

const char* check_name(strata::ModelCheck c) {
    return c == strata::ModelCheck::Identified ? "identified" : c == strata::ModelCheck::Unreadable ? "unreadable" : "refused";
}
/// classify_model's answer: "<arch>/<variant>", "refused: <why>" or "unreadable: <why>".
std::string classify(const fs::path& p) {
    strata::ModelFamily f = strata::ModelFamily::Inkling2;       // both are overwritten whatever the answer
    strata::ModelVariant v = strata::ModelVariant::Qwen35QsaMla;
    std::string err = "stale";
    const strata::ModelCheck c = strata::classify_model(p.string(), f, v, err);
    if (c == strata::ModelCheck::Identified)
        return err.empty() ? std::string(strata::model_family_arch(f)) + "/" + strata::model_variant_name(v) : "identified, but err: " + err;
    if (f != strata::ModelFamily::Unknown || v != strata::ModelVariant::Default) return "not identified, but a family is set";
    return err.empty() ? "no reason given" : std::string(check_name(c)) + ": " + err;
}
/// "<variant name>", or "refused: <why>": one answer from the file, from the one-shard model and from classify_model.
std::string variant_of(const fs::path& dir, const std::vector<Kv>& kv, const Names& names) {
    static int n = 0;
    const fs::path p = dir / ("v" + std::to_string(n++) + ".gguf");
    fixture::write(p, kv, tensors(names));
    strata::ModelVariant a = strata::ModelVariant::Qwen35QsaMla, b = strata::ModelVariant::Qwen35Dense;
    std::string ea, eb;
    const bool oka = strata::model_variant(strata::GgufFile(p.string()), a, ea);
    const bool okb = strata::model_variant(strata::GgufModel({p.string()}), b, eb);
    if (oka != okb || a != b || ea != eb) return "the file says '" + ea + "', the model '" + eb + "'";
    if (!oka && a != strata::ModelVariant::Default) return "refused, but a variant is set";
    const strata::GgufFile g(p.string());
    const strata::ModelFamily fam = strata::model_family(g);
    const std::string got = oka ? strata::model_variant_name(a) : "refused: " + ea;
    const std::string c = classify(p);
    const std::string want = oka ? std::string(strata::model_family_arch(fam)) + "/" + got : "refused: " + p.string() + ": ";
    if (c.compare(0, want.size(), want) != 0) return "model_variant says '" + got + "', classify_model '" + c + "'";
    return got;
}
std::string variant_of_shards(const fs::path& dir, const std::vector<Kv>& kv, const Names& first, const Names& second,
                              std::string* alone = nullptr, fs::path* path = nullptr) {
    static int n = 0;
    const std::string stem = "s" + std::to_string(n++);
    const fs::path a = dir / (stem + "-00001-of-00002.gguf"), b = dir / (stem + "-00002-of-00002.gguf");
    std::vector<Kv> meta = kv;
    for (const auto& k : fixture::split_keys(0, 2, first.size() + second.size())) meta.push_back(k);
    fixture::write(a, meta, tensors(first));
    fixture::write(b, fixture::split_keys(1, 2, first.size() + second.size()), tensors(second));
    strata::ModelVariant v;
    std::string err;
    if (alone) *alone = strata::model_variant(strata::GgufFile(a.string()), v, err) ? strata::model_variant_name(v) : "refused: " + err;
    if (path) *path = b;
    return strata::model_variant(strata::GgufModel::open(b.string()), v, err) ? strata::model_variant_name(v) : "refused: " + err;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

int real_model(const std::string& any) {
    try {
        const strata::GgufModel m = strata::GgufModel::open(any);
        const std::string arch = strata::check_architecture(m.meta());
        std::printf("  %zu shard(s); architecture guard: %s; engine guard: %s\n", m.size(),
                    arch.empty() ? "ok" : arch.c_str(),
                    strata::check_engine_architecture(m.meta()).empty() ? "runs"
                                                                         : strata::check_engine_architecture(m.meta()).c_str());
        if (!arch.empty()) return 1;
        const strata::ModelFamily family = strata::model_family(m.meta());
        strata::ModelVariant variant;
        std::string why;
        if (!strata::model_variant(m, variant, why)) {
            std::printf("  refused: family %s (%s), no variant: %s\n", strata::model_family_arch(family),
                        strata::model_family_title(family), why.c_str());
            return 1;
        }
        std::printf("  identified: family %s (%s), variant %s (%s)\n", strata::model_family_arch(family),
                    strata::model_family_title(family), strata::model_variant_name(variant),
                    strata::model_variant_title(variant));
        strata::ModelFamily family2;
        strata::ModelVariant variant2;
        const strata::ModelCheck c = strata::classify_model(any, family2, variant2, why);
        if (c != strata::ModelCheck::Identified || family2 != family || variant2 != variant) {
            std::printf("  classify_model disagrees: %s %s\n", check_name(c), why.c_str());
            return 1;
        }
        if (family == strata::ModelFamily::GigaChat4 || family == strata::ModelFamily::Qwen35) {
            std::printf("  layout: not checked here, the family's own engine reads its tensors\n");
            return 0;
        }
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        if (!strata::core::geometry_from_gguf(m.meta(), g, k, err)) {
            std::printf("  geometry: %s\n", err.c_str());
            return 1;
        }
        std::printf("  family %s: layers %lld (+%lld MTP), hidden %lld, attention %lld/%lld x %lld every %lld, GDN K %lld"
                    " V %lld x %lld conv %lld (%lld), MoE %lld experts top-%lld FF %lld shared %lld, hc %lld, indexer"
                    " %lld, vocab %lld\n",
                    strata::model_family_title(g.family), (long long) g.n_layers, (long long) g.n_mtp_layers,
                    (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv, (long long) g.head_dim,
                    (long long) g.qsa_interval, (long long) g.ssm_k_heads, (long long) g.ssm_v_heads,
                    (long long) g.ssm_state_size, (long long) g.ssm_conv_channels, (long long) g.ssm_d_conv,
                    (long long) g.n_expert, (long long) k, (long long) g.n_ff, (long long) g.n_ff_shexp,
                    (long long) g.hc, (long long) g.idx_q_heads, (long long) g.n_vocab);
        const std::string mm = strata::core::compiled_geometry_mismatch(g);
        std::printf("  compiled kernels: %s\n", mm.empty() ? "match" : mm.c_str());
        size_t n = 0;
        const bool ok = strata::core::check_gguf_layout(m, g, err, &n);
        std::printf("  layout: %s (%zu tensors checked)\n", ok ? "ok" : err.c_str(), n);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("model_family_test\n");
    TempDir d;
    {
        // the guards
        const fs::path q36 = d.path / "q36.gguf", fn = d.path / "fn.gguf", other = d.path / "other.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 8), {});
        fixture::write(fn, metadata("qwen4exp", kFlashNext, 8), {});
        fixture::write(other, {fixture::str("general.architecture", "llama")}, {});
        const strata::GgufFile a(q36.string()), b(fn.string()), c(other.string());
        check(strata::model_family(a) == strata::ModelFamily::Qwen35Moe &&
                  strata::model_family(b) == strata::ModelFamily::Qwen4Exp &&
                  strata::model_family(c) == strata::ModelFamily::Unknown,
              "model_family: qwen35moe, qwen4exp, unknown");
        check(strata::check_architecture(a).empty(), "the architecture guard accepts qwen35moe");
        check(strata::check_architecture(b).empty(), "the architecture guard accepts qwen4exp");
        check(strata::check_architecture(c).find("'llama'") != std::string::npos, "and refuses llama, naming it");
        const std::string e = strata::check_engine_architecture(a);
        check(e.find("Qwen3.6-35B-A3B") != std::string::npos && e.find("does not run it yet") != std::string::npos,
              "the engine guard refuses Qwen3.6: recognised, not supported yet");
        check(strata::check_engine_architecture(b).empty(), "the engine guard runs qwen4exp");
        std::vector<Kv> kv = metadata("qwen35moe", kQwen36, 8);
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen35moe.ssm.time_step_rank") { kv.erase(it); break; }
        const fs::path miss = d.path / "miss.gguf";
        fixture::write(miss, kv, {});
        check(strata::check_architecture(strata::GgufFile(miss.string())).find("ssm.time_step_rank") != std::string::npos,
              "a qwen35moe file without ssm.time_step_rank is refused, naming the key");
    }
    {
        // the geometry of the real models, from their metadata values
        const fs::path q36 = d.path / "q36g.gguf", fn = d.path / "fng.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 248320), {});
        fixture::write(fn, metadata("qwen4exp", kFlashNext, 248320), {});
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        const bool ok = geometry_of(q36, g, k, err);
        check(ok, "Qwen3.6 geometry reads" + (ok ? std::string() : ": " + err));
        check(g.family == strata::ModelFamily::Qwen35Moe && g.n_layers == 40 && g.n_mtp_layers == 1 && g.n_embd == 2048,
              "Qwen3.6: 40 trunk layers + 1 MTP block, hidden 2048");
        check(g.n_qsa_layers() == 10 && g.n_gdn_layers() == 30 && strata::core::layer_kind(g, 3) ==
                  strata::core::LayerKind::Attention && strata::core::layer_kind(g, 40) == strata::core::LayerKind::Mtp,
              "Qwen3.6: 10 attention / 30 GDN layers, layer 40 is the MTP block");
        check(g.ssm_k_heads == 16 && g.ssm_v_heads == 32 && g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096,
              "Qwen3.6 GDN: 16 K groups, 32 V heads, conv 8192, inner 4096");
        check(g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 && !g.has_indexer() && !g.has_hyper_connections(),
              "Qwen3.6 attention: 16 Q / 2 KV x 256, no indexer, no hyper-connections");
        check(g.n_expert == 256 && k == 8 && g.n_ff == 512 && g.n_ff_shexp == 512 && g.n_vocab == 248320,
              "Qwen3.6 MoE: 256 experts top-8, FF 512, shared 512; vocab 248320");
        check(!strata::core::compiled_geometry_mismatch(g).empty(), "Qwen3.6 does not match the compiled kernels");
        strata::core::ModelGeometry f;
        const bool okf = geometry_of(fn, f, k, err);
        const strata::core::ModelGeometry c;
        check(okf && strata::core::compiled_geometry_mismatch(f).empty() && k == 10 && f.n_expert == c.n_expert &&
                  f.ssm_conv_channels == c.ssm_conv_channels && f.n_vocab == c.n_vocab && f.hc_dim() == c.hc_dim(),
              "Flash-Next's metadata gives exactly the compiled geometry");
        Dims coder = kFlashNext;
        coder.experts = 256;
        const fs::path cp = d.path / "coder.gguf";
        fixture::write(cp, metadata("qwen4exp", coder, 8), {});
        check(geometry_of(cp, f, k, err) && f.n_expert == 256 && strata::core::compiled_geometry_mismatch(f).empty(),
              "the Coder's 256 experts are a run-time size, not a kernel mismatch");
        Dims wrong = kQwen36;
        wrong.inner = 4000;
        const fs::path wp = d.path / "wrong.gguf";
        fixture::write(wp, metadata("qwen35moe", wrong, 8), {});
        check(!geometry_of(wp, f, k, err) && err.find("ssm.inner_size") != std::string::npos,
              "an inconsistent ssm.inner_size is refused");
    }
    {
        // the layout tables
        check(layout_error(d.path, "qwen35moe", kTiny36, 16, nullptr).empty(),
              "a complete qwen35moe file passes its layout (incl. the nextn MTP block)");
        const std::string ef = layout_error(d.path, "qwen4exp", kTinyFlash, 16, nullptr);
        check(ef.empty(), "a complete qwen4exp file passes its layout (hyper-connections, indexer)" +
                              (ef.empty() ? std::string() : ": " + ef));
        std::string e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.1.ssm_conv1d.weight") t.shape[1] += 1;
        });
        check(e.find("blk.1.ssm_conv1d.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a wrong shape is refused, naming the tensor and both shapes");
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.4.nextn.eh_proj.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.4.nextn.eh_proj.weight", "a missing MTP tensor is refused");
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            ts.push_back({"blk.0.hc_attn_norm.weight", {64}, F32, 99});
        });
        check(e.find("blk.0.hc_attn_norm.weight") != std::string::npos && e.find("not in the") != std::string::npos,
              "a tensor the qwen35moe table does not name is refused");
        e = layout_error(d.path, "qwen4exp", kTinyFlash, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.3.indexer.k_proj.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.3.indexer.k_proj.weight", "Flash-Next: a missing indexer tensor is refused (" + e + ")");
    }
    {
        // the families with engines of their own: names, guards, and the paths that refuse them
        using strata::ModelFamily;
        bool round = true;
        for (const ModelFamily f : {ModelFamily::Qwen4Exp, ModelFamily::Qwen35Moe, ModelFamily::Inkling2,
                                    ModelFamily::GigaChat4, ModelFamily::Qwen35})
            round = round && strata::model_family_from_arch(strata::model_family_arch(f)) == f &&
                    std::string(strata::model_family_title(f)) != "an unknown model";
        check(round, "every family's architecture string leads back to it, and it has a title");
        check(strata::model_family_from_arch("qwen3") == ModelFamily::Unknown &&
                  strata::model_family_from_arch("qwen35x") == ModelFamily::Unknown &&
                  strata::model_family_from_arch("gigachat") == ModelFamily::Unknown &&
                  strata::model_family_from_arch("") == ModelFamily::Unknown,
              "a near miss of an architecture name is unknown");
        check(strata::model_family_runs(ModelFamily::Qwen4Exp) && !strata::model_family_runs(ModelFamily::GigaChat4) &&
                  !strata::model_family_runs(ModelFamily::Qwen35),
              "Flash-Next's path still runs qwen4exp only");
        const fs::path gp = d.path / "giga.gguf", qp = d.path / "q35.gguf";
        fixture::write(gp, gigachat4_metadata(), {});
        fixture::write(qp, qwen35_metadata(), {});
        const strata::GgufFile gc(gp.string()), q(qp.string());
        check(strata::model_family(gc) == ModelFamily::GigaChat4 && strata::model_family(q) == ModelFamily::Qwen35,
              "model_family: gigachat4, qwen35");
        check(strata::check_architecture(gc).empty() && strata::check_architecture(q).empty(),
              "the architecture guard accepts gigachat4 and qwen35 with the real files' keys");
        const std::string ge = strata::check_engine_architecture(gc), qe = strata::check_engine_architecture(q);
        check(has(ge, "GigaChat4") && has(ge, "does not run it") && has(qe, "Qwen3.8-27B") && has(qe, "does not run it"),
              "the engine guard refuses both by name: engines of their own");
        check(!has(ge + qe, "strata-") && !has(ge + qe, "SYCL") && !has(ge + qe, "CUDA") && !has(ge + qe, "Metal") && has(qe, "--families"),
              "without naming an engine that may not run this variant, or a backend: " + qe);
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        check(!geometry_of(qp, g, k, err) && has(err, "qwen35") && !geometry_of(gp, g, k, err) && has(err, "gigachat4"),
              "geometry_from_gguf refuses both: no Flash-Next default fills in their shapes");
        auto guard = [&](const std::vector<Kv>& kv) {
            const fs::path p = d.path / "guard.gguf";
            fixture::write(p, kv, {});
            return strata::check_architecture(strata::GgufFile(p.string()));
        };
        for (const char* key : {"qwen35.block_count", "qwen35.ssm.time_step_rank", "qwen35.rope.freq_base",
                                "qwen35.full_attention_interval"})
            check(guard(without(qwen35_metadata(), key)) == std::string("missing ") + key,
                  std::string("a qwen35 file without ") + key + " is refused, naming the key");
        for (const char* key : {"gigachat4.attention.kv_lora_rank", "gigachat4.block_count", "gigachat4.leading_dense_block_count"})
            check(guard(without(gigachat4_metadata(), key)) == std::string("missing ") + key,
                  std::string("a gigachat4 file without ") + key + " is refused, naming the key");
        // no MTP block: the converter's --no-mtp omits the key, and absent means 0 (not 1)
        const char* const nx = "qwen35.nextn_predict_layers";
        const std::vector<Kv> q64 = set(qwen35_metadata(), fixture::u32("qwen35.block_count", 64));
        check(guard(without(q64, nx)).empty(), "qwen35: 64 blocks without nextn_predict_layers (no MTP block) are accepted");
        check(guard(set(q64, fixture::u32(nx, 0))).empty(), "qwen35: 64 blocks with nextn_predict_layers 0 are accepted");
        check(has(guard(without(qwen35_metadata(), nx)), "= 65 is not a multiple of qwen35.full_attention_interval = 4"),
              "qwen35: 65 blocks without nextn_predict_layers are refused: 65 is not whole groups");
        check(has(guard(q64), "= 63 is not a multiple"), "qwen35: 64 blocks with one MTP block are refused");
        check(has(guard(set(qwen35_metadata(), fixture::u32(nx, 65))), "not smaller than qwen35.block_count") &&
                  has(guard(set(qwen35_metadata(), fixture::u32(nx, 66))), "not smaller than qwen35.block_count"),
              "qwen35: a file of MTP blocks only (or more of them than blocks) is refused");
        check(guard(without(gigachat4_metadata(), "gigachat4.nextn_predict_layers")).empty(),
              "gigachat4: a file without nextn_predict_layers is accepted (no MTP block)");
        check(has(guard(set(gigachat4_metadata(), fixture::u32("gigachat4.nextn_predict_layers", 33))), "not smaller than"),
              "gigachat4: a file of MTP blocks only is refused");
        for (const char* key : {nx, "qwen35.block_count", "qwen35.full_attention_interval", "qwen35.attention.head_count"}) {
            check(guard(set(qwen35_metadata(), fixture::i32(key, (uint64_t) -1))) == std::string(key) + " is not a count",
                  std::string("a negative ") + key + " is refused");
            check(guard(set(qwen35_metadata(), fixture::f32(key, 4.0f))) == std::string(key) + " is not a count" &&
                      guard(set(qwen35_metadata(), fixture::str(key, "4"))) == std::string(key) + " is not a count",
                  std::string("a ") + key + " that is a float or a string is refused");
        }
        check(has(guard(set(gigachat4_metadata(), fixture::i32("gigachat4.nextn_predict_layers", (uint64_t) -1))), "is not a count"),
              "a negative gigachat4.nextn_predict_layers is refused");
        check(has(guard(set(qwen35_metadata(), fixture::u32("qwen35.full_attention_interval", 0))), "at least 2") &&
                  has(guard(set(qwen35_metadata(), fixture::u32("qwen35.ssm.state_size", 0))), "qwen35.ssm.state_size is 0") &&
                  has(guard(set(qwen35_metadata(), fixture::f32("qwen35.rope.freq_base", 0))), "not a positive number"),
              "a 0 where the engine divides or sizes by the key is refused");
        std::vector<uint64_t> kinds(65, 1);
        for (size_t l = 3; l < 64; l += 4) kinds[l] = 0;
        check(guard(set(qwen35_metadata(), fixture::u32s("qwen35.attention.recurrent_layers", kinds))).empty(),
              "qwen35: a list of layer kinds that agrees with the interval is accepted");
        kinds[1] = 0;
        check(has(guard(set(qwen35_metadata(), fixture::u32s("qwen35.attention.recurrent_layers", kinds))),
                  "recurrent_layers[1] = 0, but qwen35.full_attention_interval = 4 makes layer 1 a GDN layer"),
              "qwen35: a list that does not (llama.cpp's test fixtures) is refused");
    }
    {
        // qwen35's variants
        using strata::ModelVariant;
        std::set<std::string> names, titles;
        for (const ModelVariant v : {ModelVariant::Default, ModelVariant::Qwen35Dense, ModelVariant::Qwen35Qsa,
                                     ModelVariant::Qwen35QsaMla}) {
            names.insert(strata::model_variant_name(v));
            titles.insert(strata::model_variant_title(v));
        }
        check(names.size() == 4 && titles.size() == 4, "every variant has a name and a title of its own");
        const std::vector<Kv> dense = qwen35_metadata(), qsa = with_indexer(dense), mla = with_mla(qsa);
        const fs::path& dir = d.path;
        std::string v = variant_of(dir, dense, dense_names());
        check(v == "qwen35-dense", "Dense: attn_k / attn_v on every attention layer, no indexer (" + v + ")");
        v = variant_of(dir, qsa, qsa_names());
        check(v == "qwen35-qsa", "QSA: the indexer's keys and its five tensors too (" + v + ")");
        v = variant_of(dir, mla, mla_names());
        check(v == "qwen35-qsa-mla", "QSA-MLA: a KV rank, the four latent projections, no attn_k / attn_v (" + v + ")");
        v = variant_of(dir, with_mla(dense, 0), dense_names());
        check(v == "qwen35-dense", "a KV rank of 0 is not MLA (" + v + ")");
        {
            auto no_mtp = [](std::vector<Kv> kv) {
                return without(set(std::move(kv), fixture::u32("qwen35.block_count", 64)), "qwen35.nextn_predict_layers");
            };
            v = variant_of(dir, no_mtp(dense), dense_names(64, false));
            std::string w = variant_of(dir, no_mtp(qsa), qsa_names(64, false));
            check(v == "qwen35-dense" && w == "qwen35-qsa", "without an MTP block: 64 blocks, no nextn key (" + v + ", " + w + ")");
            w = variant_of(dir, no_mtp(mla), mla_names(64, false));
            check(w == "qwen35-qsa-mla", "MLA without an MTP block (" + w + ")");
            w = variant_of(dir, no_mtp(mla), less(mla_names(64, false), "blk.63.attn_kv_a_mqa.weight"));
            check(has(w, "refused: missing blk.63.attn_kv_a_mqa.weight"), "and its last attention layer is 63: " + w);
            v = variant_of(dir, no_mtp(dense), less(dense_names(64, false), "blk.63.attn_v.weight"));
            check(has(v, "refused: missing blk.63.attn_v.weight"), "which Dense checks too: " + v);
            // an absent key is 0 MTP blocks, so every block counts: 65 of them do not divide, 68 have a 17th attention layer
            const auto trunk_of = [&](const std::vector<Kv>& kv, uint32_t blocks) {
                return without(set(kv, fixture::u32("qwen35.block_count", blocks)), "qwen35.nextn_predict_layers");
            };
            for (const auto& kv : {dense, qsa, mla}) {
                v = variant_of(dir, trunk_of(kv, 65), dense_names(64, false));
                check(has(v, "refused: qwen35.block_count - nextn_predict_layers = 65 is not a multiple"), "65 blocks and no nextn key: " + v);
            }
            v = variant_of(dir, trunk_of(dense, 68), dense_names(68, false));
            check(v == "qwen35-dense", "68 blocks, no nextn key (" + v + ")");
            v = variant_of(dir, trunk_of(dense, 68), dense_names(64, false));
            check(has(v, "refused: missing blk.67.attn_k.weight"), "whose last attention layer is 67: " + v);
        }

        // a file that is not the whole of one variant: refused with the reason, not classified by one half of it
        auto refuses = [&](const std::vector<Kv>& kv, const Names& names, const char* why, const std::string& what) {
            const std::string r = variant_of(dir, kv, names);
            check(has(r, "refused: ") && has(r, why), what + (has(r, why) ? "" : ": " + r));
        };
        Names sidecar = {"output.weight", "output_norm.weight", "token_embd.weight", "blk.64.attn_k.weight",
                         "blk.64.attn_v.weight", "blk.64.attn_q.weight", "blk.64.nextn.eh_proj.weight", "blk.64.ffn_up.weight"};
        refuses(dense, sidecar, "missing blk.3.attn_k.weight", "an MTP-only sidecar (blk.64 alone) is not a Dense model");
        refuses(dense, {}, "no layer tensor", "nor is a file of metadata only");
        refuses(qsa, {"token_embd.weight"}, "no layer tensor", "also with an indexer's keys");
        refuses(dense, trunk_names(), "missing blk.3.attn_k.weight", "Dense without any trunk attn_k / attn_v is refused");
        refuses(dense, less(dense_names(), "blk.31.attn_v.weight"), "missing blk.31.attn_v.weight", "Dense with one attn_v missing");
        refuses(dense, less(dense_names(), "blk.63.attn_k.weight"), "missing blk.63.attn_k.weight", "Dense with the last attn_k missing");
        for (const char* s : kIndexer)
            refuses(qsa, less(qsa_names(), std::string("blk.31.") + s), (std::string("missing blk.31.") + s).c_str(),
                    std::string("QSA with one ") + s + " missing");
        refuses(qsa, less(qsa_names(), "blk.7.attn_k.weight"), "missing blk.7.attn_k.weight", "QSA with one attn_k missing");
        refuses(qsa, plus(dense_names(), {"blk.3.indexer.q_proj.weight"}), "missing blk.3.indexer.k_proj.weight", "QSA of one tensor");
        refuses(qsa, plus(qsa_names(), {"blk.3.indexer.bogus"}), "blk.3.indexer.bogus is not a tensor of", "indexer.bogus");
        refuses(qsa, plus(dense_names(), {"blk.3.indexer.bogus"}), "missing blk.3.indexer.q_proj.weight", "indexer.bogus alone");
        refuses(qsa, plus(qsa_names(), {"blk.64.indexer.q_proj.weight"}), "blk.64.indexer.q_proj.weight is not", "an indexer tensor in the MTP block");
        {
            Names n = dense_names();
            for (const char* s : kIndexer) n.insert(std::string("blk.64.") + s);
            refuses(qsa, n, "missing blk.3.indexer.q_proj.weight", "an indexer in the MTP block only");
            refuses(dense, n, "attention.indexer.head_count is missing or 0", "the same without its keys");
        }
        refuses(qsa, plus(qsa_names(), {"blk.4.indexer.q_proj.weight"}), "blk.4.indexer.q_proj.weight is not", "an indexer tensor on a GDN layer");
        for (const char* s : {"indexer.q_proj.weight", "mtp.blk.3.indexer.q_proj.weight", "blk.3x.indexer.q_proj.weight", "v.indexer.x"})
            refuses(qsa, plus(qsa_names(), {s}), (std::string(s) + " is not a tensor of").c_str(), std::string("a stray ") + s);
        refuses(qsa, dense_names(), "missing blk.3.indexer.q_proj.weight", "indexer keys without its tensors");
        for (const char* k : {"head_count", "key_length", "top_k"}) {
            const std::string key = std::string("qwen35.attention.indexer.") + k;
            refuses(without(qsa, key), qsa_names(), (key + " is missing or 0").c_str(), "QSA without " + key);
            refuses(set(qsa, fixture::u32(key, 0)), qsa_names(), (key + " is missing or 0").c_str(), "QSA with " + key + " 0");
        }
        refuses(dense, qsa_names(), "attention.indexer.head_count is missing or 0", "indexer tensors without any key: no default is assumed");
        refuses(with_mla(dense), mla_names(), "attention.indexer.head_count is missing or 0", "MLA without the indexer's keys");
        {
            Names n = trunk_names();
            add_attn(n, kMla);
            refuses(with_mla(dense), n, "no sparse indexer", "MLA without an indexer");
            refuses(mla, n, "missing blk.3.indexer.q_proj.weight", "MLA with the indexer's keys and not its tensors");
            refuses(with_mla(dense), dense_names(), "no sparse indexer", "an MLA rank on a Dense file");
        }
        refuses(mla, qsa_names(), "missing blk.3.attn_kv_a_mqa.weight", "an MLA rank without its tensors");
        refuses(qsa, mla_names(), "mla_kv_lora_rank is missing or 0", "MLA tensors without the rank");
        refuses(set(mla, fixture::u32("qwen35.attention.mla_kv_lora_rank", 0)), mla_names(), "mla_kv_lora_rank is missing or 0", "with a rank of 0");
        for (const char* s : kMla)
            refuses(mla, less(mla_names(), std::string("blk.63.") + s), (std::string("missing blk.63.") + s).c_str(),
                    std::string("MLA with one ") + s + " missing");
        refuses(mla, plus(mla_names(), {"blk.7.attn_k.weight"}), "blk.7.attn_k.weight beside blk.7's MLA tensors", "a layer with MLA and a plain attn_k");
        refuses(mla, plus(mla_names(), {"blk.7.attn_v.weight"}), "blk.7.attn_v.weight beside", "a layer with MLA and a plain attn_v");
        {
            Names n = mla_names();   // layer 31 plain, the others MLA
            for (const char* s : kMla) n.erase(std::string("blk.31.") + s);
            n.insert("blk.31.attn_k.weight");
            n.insert("blk.31.attn_v.weight");
            refuses(mla, n, "missing blk.31.attn_kv_a_mqa.weight", "MLA on some layers, plain on one");
        }
        refuses(qsa, plus(qsa_names(), {"blk.31.attn_k_b.weight"}), "mla_kv_lora_rank is missing or 0", "QSA with a stray MLA tensor");
        refuses(dense, plus(dense_names(), {"blk.64.attn_k_rope.weight"}), "mla_kv_lora_rank is missing or 0", "Dense with one in the MTP block");
        refuses(mla, plus(mla_names(), {"blk.64.attn_v_b.weight"}), "blk.64.attn_v_b.weight is not a tensor of", "MLA with one in the MTP block");
        v = variant_of(dir, dense, plus(dense_names(), {"blk.3.attn_k_bias.weight", "blk.3.attn_k_norm.weight", "my_indexer.x"}));
        check(v == "qwen35-dense", "only whole names between the dots are the indexer's or MLA's (" + v + ")");
        refuses(set(qsa, fixture::str("qwen35.attention.mla_kv_lora_rank", "512")), qsa_names(), "mla_kv_lora_rank is not a count", "a rank that is a string");
        refuses(set(qsa, fixture::i32("qwen35.attention.mla_kv_lora_rank", (uint64_t) -512)), qsa_names(), "mla_kv_lora_rank is not a count", "a negative rank");
        refuses(set(qsa, fixture::i32("qwen35.attention.indexer.top_k", (uint64_t) -1)), qsa_names(), "indexer.top_k is not a count", "a negative top_k");
        refuses(without(dense, "qwen35.nextn_predict_layers"), dense_names(), "= 65 is not a multiple", "layers that are not whole groups");

        // the other families have one variant; an architecture Strata does not know has none
        Names other = {"blk.3.indexer.attn_k.weight", "blk.3.attn_kv_a_mqa.weight", "blk.3.attn_k_b.weight"};
        v = variant_of(dir, gigachat4_metadata(), other);
        check(v == "default", "GigaChat4's own MLA and indexer tensors are not a qwen35 variant (" + v + ")");
        v = variant_of(dir, metadata("qwen4exp", kFlashNext, 8), other);
        check(v == "default", "Flash-Next's indexer is not a qwen35 variant (" + v + ")");
        v = variant_of(dir, metadata("qwen35moe", kQwen36, 8), {});
        check(v == "default", "qwen35moe is not qwen35 (" + v + ")");
        refuses({fixture::str("general.architecture", "llama")}, qsa_names(), "'llama'", "an unknown architecture has no variant, whatever its tensors");
        refuses({fixture::u32("qwen35.block_count", 65)}, dense_names(), "missing general.architecture", "nor has a file without one");

        // a split model: the metadata in shard 1, the tensors that tell the variants apart in shard 2
        std::string alone;
        fs::path last;
        v = variant_of_shards(dir, qsa, {}, qsa_names(), &alone, &last);
        check(v == "qwen35-qsa" && classify(last) == "qwen35/qwen35-qsa", "split: the tensors of shard 2 count (" + v + ", " + classify(last) + ")");
        check(has(alone, "refused: ") && has(alone, "split.count 2"), "split: one shard alone is not classified");
        Names half = mla_names(), rest;
        for (const char* s : kMla) {
            half.erase(std::string("blk.31.") + s);
            rest.insert(std::string("blk.31.") + s);
        }
        v = variant_of_shards(dir, mla, half, rest);
        check(v == "qwen35-qsa-mla", "split: one layer's MLA tensors in another shard (" + v + ")");
        v = variant_of_shards(dir, qsa, dense_names(), {"blk.3.indexer.q_proj.weight"}, nullptr, &last);
        check(has(v, "missing blk.3.indexer.k_proj.weight") && has(classify(last), "refused: "), "split: a part of a variant over shards is refused");
        v = variant_of_shards(dir, metadata("qwen4exp", kFlashNext, 8), {}, other, &alone);
        check(v == "default" && alone == "default", "split: one shard is enough for a family of one variant");
    }
    {
        // classify_model: what the family switch asks, and what it does with each answer
        const fs::path& dir = d.path;
        const std::vector<Kv> dense = qwen35_metadata();
        check(classify(dir / "absent.gguf").find("unreadable: cannot open") == 0, "classify_model: a path that is not there is the caller's to report");
        check(classify(dir).find("unreadable: ") == 0, "so is a folder (a pack)");
        const fs::path text = dir / "text.gguf", empty = dir / "empty.gguf", v2 = dir / "v2.gguf", cut = dir / "cut.gguf";
        std::ofstream(text) << "not a model";
        std::ofstream(empty).flush();
        check(classify(text).find("unreadable: ") == 0 && classify(empty).find("unreadable: ") == 0, "so is another format, and an empty file");
        std::ofstream(v2, std::ios::binary) << std::string("GGUF\x02\0\0\0", 8) << std::string(16, '\0');
        check(has(classify(v2), "refused: ") && has(classify(v2), "GGUF v2"), "a GGUF of another version is refused");
        std::ofstream(cut, std::ios::binary) << std::string("GGUF\x03\0\0\0\x09", 9);
        check(has(classify(cut), "refused: ") && has(classify(cut), "unexpected end"), "a truncated header is refused, without an exception");
        const fs::path one = dir / "gone-00001-of-00002.gguf";
        std::vector<Kv> kv = dense;
        for (const auto& k : fixture::split_keys(0, 2, 4)) kv.push_back(k);
        fixture::write(one, kv, tensors({"blk.0.attn_qkv.weight"}));
        check(has(classify(one), "refused: ") && has(classify(one), "missing model shard"), "a missing shard is refused, naming it");
        const fs::path ok = dir / "c.gguf";
        fixture::write(ok, dense, tensors(dense_names()));
        check(classify(ok) == "qwen35/qwen35-dense", "a whole Dense file is identified");
        fixture::write(ok, without(dense, "qwen35.ssm.state_size"), tensors(dense_names()));
        check(has(classify(ok), "refused: ") && has(classify(ok), "missing qwen35.ssm.state_size"), "its guard runs too");
        fixture::write(ok, without(gigachat4_metadata(), "gigachat4.vocab_size"), {});
        check(has(classify(ok), "refused: ") && has(classify(ok), "missing gigachat4.vocab_size"), "gigachat4's as well");
        fixture::write(ok, gigachat4_metadata(), {});
        check(classify(ok) == "gigachat4/default", "gigachat4 is identified");
        fixture::write(ok, {fixture::str("general.architecture", "qwen35moe")}, {});
        check(classify(ok) == "qwen35moe/default", "the older families keep their own engines' guards");
        fixture::write(ok, {fixture::str("general.architecture", "llama")}, {});
        check(has(classify(ok), "refused: ") && has(classify(ok), "'llama' is not a model family Strata knows"), "an unknown architecture is refused by name");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

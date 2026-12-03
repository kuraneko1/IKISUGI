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
//     files, in one file and over shards, and a file that contradicts itself refused with the reason.
//
// `model_family_test --real SHARD`: the same view of a real model (headers only): family and variant, geometry, the
// kernels' verdict and the layout check over every shard.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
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

/// Layer tensors by name: one GDN layer, one attention layer, the MTP block (which keeps attn_k / attn_v in every variant).
std::vector<Tensor> named(const std::vector<std::string>& names) {
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    for (const auto& n : names) ts.push_back({n, {8, 2}, F32, seed++});
    return ts;
}
const std::vector<std::string> kTrunk = {"token_embd.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_conv1d.weight",
                                         "blk.3.attn_q.weight", "blk.3.attn_output.weight", "blk.64.attn_k.weight",
                                         "blk.64.attn_v.weight", "blk.64.nextn.eh_proj.weight"};
const std::vector<std::string> kDenseKv = {"blk.3.attn_k.weight", "blk.3.attn_v.weight"};
const std::vector<std::string> kIndexer = {"blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight",
                                           "blk.3.indexer.q_norm.weight", "blk.3.indexer.k_norm.weight",
                                           "blk.3.indexer.k_norm.pre_weight"};
const std::vector<std::string> kMla = {"blk.3.attn_kv_a_mqa.weight", "blk.3.attn_k_b.weight", "blk.3.attn_v_b.weight",
                                       "blk.3.attn_k_rope.weight"};
std::vector<Tensor> tensors(std::initializer_list<std::vector<std::string>> groups) {
    std::vector<std::string> all;
    for (const auto& g : groups) all.insert(all.end(), g.begin(), g.end());
    return named(all);
}

/// "<variant name>", or "refused: <why>": the same answer from the file and from the one-shard model.
std::string variant_of(const fs::path& dir, const std::vector<Kv>& kv, const std::vector<Tensor>& ts) {
    static int n = 0;
    const fs::path p = dir / ("v" + std::to_string(n++) + ".gguf");
    fixture::write(p, kv, ts);
    auto name = [](auto&& f) -> std::string {
        try {
            return strata::model_variant_name(f());
        } catch (const std::runtime_error& e) {
            return std::string("refused: ") + e.what();
        }
    };
    const std::string a = name([&] { return strata::model_variant(strata::GgufFile(p.string())); });
    const std::string b = name([&] { return strata::model_variant(strata::GgufModel({p.string()})); });
    return a == b ? a : "the file says '" + a + "', the model '" + b + "'";
}
std::string variant_of_shards(const fs::path& dir, const std::vector<Kv>& kv, const std::vector<Tensor>& first,
                              const std::vector<Tensor>& second, std::string* alone = nullptr) {
    static int n = 0;
    const std::string stem = "s" + std::to_string(n++);
    const fs::path a = dir / (stem + "-00001-of-00002.gguf"), b = dir / (stem + "-00002-of-00002.gguf");
    std::vector<Kv> meta = kv;
    for (const auto& k : fixture::split_keys(0, 2, first.size() + second.size())) meta.push_back(k);
    fixture::write(a, meta, first);
    fixture::write(b, fixture::split_keys(1, 2, first.size() + second.size()), second);
    if (alone) {
        try {
            *alone = strata::model_variant_name(strata::model_variant(strata::GgufFile(a.string())));
        } catch (const std::runtime_error& e) {
            *alone = std::string("refused: ") + e.what();
        }
    }
    try {
        return strata::model_variant_name(strata::model_variant(strata::GgufModel::open(b.string())));
    } catch (const std::runtime_error& e) {
        return std::string("refused: ") + e.what();
    }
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
        const strata::ModelVariant variant = strata::model_variant(m);   // throws: refused, below
        std::printf("  identified: family %s (%s), variant %s (%s)\n", strata::model_family_arch(family),
                    strata::model_family_title(family), strata::model_variant_name(variant),
                    strata::model_variant_title(variant));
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
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        check(!geometry_of(qp, g, k, err) && has(err, "qwen35") && !geometry_of(gp, g, k, err) && has(err, "gigachat4"),
              "geometry_from_gguf refuses both: no Flash-Next default fills in their shapes");
        for (const char* key : {"qwen35.nextn_predict_layers", "qwen35.ssm.time_step_rank", "qwen35.rope.freq_base"}) {
            const fs::path mp = d.path / "q35-miss.gguf";
            fixture::write(mp, without(qwen35_metadata(), key), {});
            check(strata::check_architecture(strata::GgufFile(mp.string())) == std::string("missing ") + key,
                  std::string("a qwen35 file without ") + key + " is refused, naming the key");
        }
        {
            const fs::path mp = d.path / "giga-miss.gguf";
            fixture::write(mp, without(gigachat4_metadata(), "gigachat4.attention.kv_lora_rank"), {});
            check(strata::check_architecture(strata::GgufFile(mp.string())) == "missing gigachat4.attention.kv_lora_rank",
                  "a gigachat4 file without attention.kv_lora_rank is refused, naming the key");
            const fs::path bp = d.path / "q35-blocks.gguf";
            std::vector<Kv> kv = without(qwen35_metadata(), "qwen35.block_count");
            kv.push_back(fixture::u32("qwen35.block_count", 64));
            fixture::write(bp, kv, {});
            check(has(strata::check_architecture(strata::GgufFile(bp.string())), "full_attention_interval"),
                  "a qwen35 layer count that is not whole GDN / attention groups is refused");
        }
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
        std::string v = variant_of(dir, dense, tensors({kTrunk, kDenseKv}));
        check(v == "qwen35-dense", "Dense: no indexer, attn_k / attn_v (" + v + ")");
        v = variant_of(dir, qsa, tensors({kTrunk, kDenseKv, kIndexer}));
        check(v == "qwen35-qsa", "QSA: the indexer's keys and tensors (" + v + ")");
        v = variant_of(dir, mla, tensors({kTrunk, kIndexer, kMla}));
        check(v == "qwen35-qsa-mla", "QSA-MLA: a KV rank and the latent projections on top (" + v + ")");
        v = variant_of(dir, dense, tensors({kTrunk, kDenseKv, kIndexer}));
        check(v == "qwen35-qsa", "QSA by its tensors alone (" + v + ")");
        v = variant_of(dir, dense, {});
        check(v == "qwen35-dense", "metadata only: Dense (" + v + ")");
        v = variant_of(dir, qsa, {});
        check(v == "qwen35-qsa", "metadata only: QSA by its keys (" + v + ")");
        v = variant_of(dir, mla, {});
        check(v == "qwen35-qsa-mla", "metadata only: QSA-MLA by its keys (" + v + ")");
        v = variant_of(dir, with_mla(dense, 0), tensors({kTrunk, kDenseKv}));
        check(v == "qwen35-dense", "a KV rank of 0 is not MLA (" + v + ")");
        v = variant_of(dir, dense, tensors({kTrunk, kDenseKv, {"mtp.blk.3.indexer.q_proj.weight", "blk.indexer.x", "blk.3x.indexer.y",
                                                               "indexer.q_proj.weight", "blk.3.attn_k_bias.weight"}}));
        check(v == "qwen35-dense", "only a whole blk.N.indexer. / MLA name counts (" + v + ")");

        // a file that contradicts itself: refused with the reason, not classified by one half of it
        v = variant_of(dir, with_mla(dense), tensors({kTrunk, kMla}));
        check(has(v, "refused: ") && has(v, "mla_kv_lora_rank = 512") && has(v, "no sparse indexer"),
              "MLA without an indexer is refused");
        v = variant_of(dir, with_mla(dense), {});
        check(has(v, "refused: ") && has(v, "no sparse indexer"), "also by its keys alone");
        v = variant_of(dir, mla, tensors({kTrunk, kDenseKv, kIndexer}));
        check(has(v, "refused: ") && has(v, "no blk.N.attn_kv_a_mqa"), "an MLA rank without its tensors is refused");
        v = variant_of(dir, qsa, tensors({kTrunk, kIndexer, kMla}));
        check(has(v, "refused: ") && has(v, "blk.3.attn_kv_a_mqa.weight") && has(v, "missing or 0"),
              "MLA tensors without the rank are refused, naming one");
        v = variant_of(dir, qsa, tensors({kTrunk, kDenseKv}));
        check(has(v, "refused: ") && has(v, "no blk.N.indexer.* tensor"), "indexer keys without its tensors are refused");
        std::vector<Kv> text = qsa;
        text.push_back(fixture::str("qwen35.attention.mla_kv_lora_rank", "512"));
        v = variant_of(dir, text, {});
        check(has(v, "refused: ") && has(v, "mla_kv_lora_rank is not a count"), "a rank that is not a count is refused");

        // the other families have one variant; an architecture Strata does not know has none
        v = variant_of(dir, gigachat4_metadata(), tensors({kTrunk, kIndexer, kMla}));
        check(v == "default", "GigaChat4's own MLA and indexer tensors are not a qwen35 variant (" + v + ")");
        v = variant_of(dir, metadata("qwen4exp", kFlashNext, 8), tensors({kIndexer}));
        check(v == "default", "Flash-Next's indexer is not a qwen35 variant (" + v + ")");
        v = variant_of(dir, metadata("qwen35moe", kQwen36, 8), {});
        check(v == "default", "qwen35moe is not qwen35 (" + v + ")");
        v = variant_of(dir, {fixture::str("general.architecture", "llama")}, tensors({kIndexer}));
        check(has(v, "refused: ") && has(v, "'llama'"), "an unknown architecture has no variant, whatever its tensors");
        v = variant_of(dir, {fixture::u32("qwen35.block_count", 65)}, {});
        check(has(v, "refused: ") && has(v, "missing general.architecture"), "nor has a file without one");

        // a split model: the metadata in shard 1, the tensors that tell the variants apart in shard 2
        std::string alone;
        v = variant_of_shards(dir, dense, {}, tensors({kTrunk, kDenseKv, kIndexer}), &alone);
        check(v == "qwen35-qsa", "split: the indexer tensors of shard 2 count (" + v + ")");
        check(has(alone, "refused: ") && has(alone, "split.count 2"), "split: one shard alone is not classified");
        v = variant_of_shards(dir, mla, tensors({kTrunk}), tensors({kIndexer, kMla}));
        check(v == "qwen35-qsa-mla", "split: QSA-MLA (" + v + ")");
        v = variant_of_shards(dir, dense, tensors({kTrunk}), tensors({kDenseKv}));
        check(v == "qwen35-dense", "split: Dense (" + v + ")");
        v = variant_of_shards(dir, qsa, tensors({kTrunk}), tensors({kMla, kIndexer}));
        check(has(v, "refused: ") && has(v, "missing or 0"), "split: a contradiction across shards is refused");
        v = variant_of_shards(dir, metadata("qwen4exp", kFlashNext, 8), {}, tensors({kIndexer}), &alone);
        check(v == "default" && alone == "default", "split: one shard is enough for a family of one variant");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

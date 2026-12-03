// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture, and which
// variant of the family (ModelVariant: one architecture whose files differ in the attention mechanism).
//
// Strata was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  The ENGINE runs only the families `model_family_runs`
// names; a recognised family it does not run yet is refused with `model_family_not_supported`, not mis-run.
//
// This header and gguf_reader.hpp (`model_family`, `model_variant`) are the ONE place a model is identified, before any
// GPU allocation (docs/MODEL_ADDITION_RULES.md, rule 1).  tools/check_model_boundaries.py reads the enums and the
// switches below; a variant's name starts with its family's name (ModelFamily::Qwen35 -> ModelVariant::Qwen35Dense).
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Inkling2,    ///< Inkling-2-Mini (looped core, attention residuals, shortconv, rel-pos bias, SITU MoE)
    GigaChat4,   ///< GigaChat 4 (MLA + sparse indexer + GDN, MoE): src/gigachat4
    Qwen35,      ///< Qwen3.8-27B (`qwen35`: GDN + full attention 3:1, dense FFN); its files differ by ModelVariant
};

/// The variants of one family: files of the same architecture whose attention mechanism, and so whose tensors and
/// engine, differ.  Told apart by metadata keys and tensor names (gguf_reader.hpp, `model_variant`).
enum class ModelVariant {
    Default = 0,   ///< the family has one variant
    Qwen35Dense,   ///< full attention on attn_k / attn_v, no indexer
    Qwen35Qsa,     ///< QSA v2: the sparse indexer (blk.N.indexer.*) over FP16 attn_k / attn_v
    Qwen35QsaMla,  ///< QSA v2 over a latent KV (attention.mla_kv_lora_rank, blk.N.attn_kv_a_mqa)
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "inkling2") return ModelFamily::Inkling2;
    if (arch == "gigachat4") return ModelFamily::GigaChat4;
    if (arch == "qwen35") return ModelFamily::Qwen35;
    return ModelFamily::Unknown;
}

/// The GGUF architecture string (also the metadata key prefix: "<arch>.block_count").
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Inkling2:
        return "inkling2";
    case ModelFamily::GigaChat4:
        return "gigachat4";
    case ModelFamily::Qwen35:
        return "qwen35";
    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::Inkling2:
        return "Inkling-2-Mini";
    case ModelFamily::GigaChat4:
        return "GigaChat4";
    case ModelFamily::Qwen35:
        return "Qwen3.8-27B";
    default:
        return "an unknown model";
    }
}

/// The variant's name for flags and logs.
inline const char* model_variant_name(ModelVariant v) {
    switch (v) {
    case ModelVariant::Qwen35Dense:
        return "qwen35-dense";
    case ModelVariant::Qwen35Qsa:
        return "qwen35-qsa";
    case ModelVariant::Qwen35QsaMla:
        return "qwen35-qsa-mla";
    default:
        return "default";
    }
}

/// The variant's name for messages (a family of one variant has its family's title).
inline const char* model_variant_title(ModelVariant v) {
    switch (v) {
    case ModelVariant::Qwen35Dense:
        return "Qwen3.8-27B Dense";
    case ModelVariant::Qwen35Qsa:
        return "Qwen3.8-27B QSA v2 FP16";
    case ModelVariant::Qwen35QsaMla:
        return "Qwen3.8-27B QSA v2 MLA";
    default:
        return "the default variant";
    }
}

/// Whether Flash-Next's engine path runs the family.  Qwen3.6 has an engine path of its own (src/qwen35), which the
/// CUDA and HIP builds of `strata` switch to at the top of main(); the Intel Arc (SYCL) build has none yet, so there
/// (and on Flash-Next's path) the family is refused with `model_family_not_supported`.
inline bool model_family_runs(ModelFamily f) { return f == ModelFamily::Qwen4Exp; }

/// The refusal for a recognised family the engine does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Strata knows";
    if (f == ModelFamily::GigaChat4 || f == ModelFamily::Qwen35)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') is recognised, but this engine path does not run it: the family is run by standalone engines of its "
               "own. Use the one for this model, or a Qwen3.8-Flash-Next model file";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Strata; this build does not run it yet (the Intel "
           "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
}

}  // namespace strata

#pragma once

// Hy4.1-flash family scaffold: architecture identity and checkpoint shape.
//
// This header is the registration point for the hy4flash family. It holds no
// kernels and no engine. Per docs/MODEL_ADDITION.md, model discrimination
// lives only here (loader-side architecture verification) and at launch
// (family choice); kernels added later receive shape constants from
// checkpoint metadata and never branch on model identity.
//
// Status: scaffold only. There is no strata-hy4flash binary yet and no
// checkpoint can be loaded. See docs/HY41_FLASH.md for the porting plan.

#include <cstdint>
#include <string_view>

namespace strata::hy4flash {

// The general.architecture value stamped in GGUF metadata for this family.
// The loader must verify it and fail loudly on mismatch; model identity is
// never inferred from a file or directory name.
inline constexpr std::string_view kArchitecture = "hy_v4_flash";

// Checkpoint shape of Tencent Hy4.1-flash (same skeleton as Hy4-flash).
// These are documentation constants for the port; the loader will read the
// authoritative values from checkpoint metadata once it exists.
inline constexpr std::int64_t kLayers = 42;
inline constexpr std::int64_t kRoutedExperts = 512;
inline constexpr std::int64_t kExpertsPerToken = 16;  // plus one shared expert
inline constexpr std::int64_t kContextTokens = 1048576;

// Loader-side architecture check. Returns true only for this family's
// stamped architecture string.
inline constexpr bool verify_architecture(std::string_view stamped) {
    return stamped == kArchitecture;
}

}  // namespace strata::hy4flash

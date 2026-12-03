// include/strata/qwen27b_dense/engine.hpp - the Qwen3.8-27B engine for files with full attention (ModelVariant::Qwen35Dense) as a
// library: `strata` hands such a model to it (THE FAMILY SWITCH), and strata-qwen27b is a thin wrapper around the same entry point.
#pragma once

namespace strata::qwen27b_dense {

/// The engine's command line (--model / --native / -m, --max-context / --ctx, --chunk, --tokens, -n, --mtp / --mtp-k,
/// --draft-vocab-file, --loop-adapter ..., --serve, --bench-pp / --bench-tg).  Returns the process exit code: 2 for a file that is
/// not a Qwen3.8-27B Dense model or not a whole one, said before anything is allocated on the GPU.
int run(int argc, char** argv);

}  // namespace strata::qwen27b_dense

#pragma once
// src/qwen35_common/qwen35_types.hpp - plain types and constants shared by host and device code of the qwen35 engines.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace strata::qwen35_common {

static constexpr int kGdnChunk = 16;        // tokens per chunk of the WY GDN prefill
static constexpr int kSpecMaxDrafts = 5;    // draft tokens of one speculative round
static constexpr int kSpecBlockLen = 6;     // 1 anchor + kSpecMaxDrafts

// The MTP block's KV cache formats.
static constexpr int kMtpKvFp16 = 0;
static constexpr int kMtpKvQ8_0 = 1;
static constexpr int kMtpKvQ4_0 = 2;

__host__ __device__ __forceinline__ size_t mtp_kv_row_bytes(int fmt, int hd) {
    if (fmt == kMtpKvFp16) return (size_t) hd * 2;
    if (fmt == kMtpKvQ8_0) return (size_t) (hd / 32) * 34;
    return (size_t) (hd / 32) * 18;
}

/// A token tree that one forward pass verifies (two branches from one root).
struct TreeDesc {
    int32_t n;                  // 1 <= T <= 8
    int32_t max_depth;          // max(depth[0..n-1])
    int8_t  parent[8];          // parent[0] = -1
    int8_t  depth[8];           // depth[0] = 0
    int8_t  anc_at_depth[8][8]; // [t][d] = node index at depth d along root->t (-1 if d > depth[t])
    int8_t  branch_start;       // first node of Branch B (or n if single-branch)
    int8_t  pad[3];
};

/// The accepted path of a TreeDesc.
struct TreePath {
    int32_t node[8];            // root->accepted leaf indices, node[0] == 0
    int32_t n_kept;             // 1 <= n_kept <= 8
};

}  // namespace strata::qwen35_common

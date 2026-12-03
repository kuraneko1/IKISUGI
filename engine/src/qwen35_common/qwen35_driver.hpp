#pragma once
// src/qwen35_common/qwen35_driver.hpp - the command line, the benchmark, the generator and the serve protocol of a qwen35 engine
// (stdin: GEN ...; stdout: READY / RESUME / PP / T / DONE / ERR).
#include "qwen35_trunk.hpp"

#include <functional>
#include <string>
#include <vector>

namespace strata::qwen35_common {

/// The options every qwen35 engine takes.
struct RunOptions {
    std::string model_path;
    bool no_cuda_graph = false;
    std::string tokens_str = "9707";
    std::string tokens_file;
    std::string dump_logits;
    int n_gen = 16;
    int ctx = 32768;
    int chunk = 1024;
    bool chunk_explicit = false;
    int bench_pp = 0;
    int bench_tg = 0;
    int gemm_t = 8;
    bool do_profile = false;
    bool do_profile_detail = false;
    bool fast_multi = false;
    int max_drafts = kSpecMaxDrafts;
    float draft_thresh = 0.30f;
    bool use_hmma = false;
    bool adaptive_spec = true;
    bool use_mtp = false;
    int mtp_k_fmt = kMtpKvQ8_0;
    int mtp_v_fmt = kMtpKvQ8_0;
    LoadOptions load;        // want_mtp follows use_mtp
    SampleParams sample;
    bool serve = false;
    bool help = false;
};

/// The arguments, read one after another.  A missing or malformed value says so and ends the process with 2.
class Args {
public:
    Args(int argc, char** argv) : argc_(argc), argv_(argv) {}
    bool next(std::string& a) {
        if (++i_ >= argc_) return false;
        a = name_ = argv_[i_];
        return true;
    }
    std::string value();
    int value_int();
    float value_float();
    uint64_t value_u64();

private:
    int argc_;
    char** argv_;
    int i_ = 0;
    std::string name_;
};

/// Takes `a` when it is a common option.
bool parse_common_option(const std::string& a, Args& args, RunOptions& o);

/// The options' effect on the engine, the process environment and the MMVQ kernels.  Before TrunkEngine::init.
void apply_options(const RunOptions& o, TrunkEngine& eng);

/// A speculative decoder a family offers besides plain decoding.
struct SpecMode {
    std::string label;            // "MTP(k=3)"
    /// One round from the anchor token: appends the accepted drafts and the next anchor to `out`, returns that anchor.
    std::function<int32_t(int32_t anchor, std::vector<int32_t>& out, int& n_accept, int* n_draft, const SampleParams* sp, uint64_t seed,
                          const int32_t* pen_tail, int64_t pen_tail_n, int cap)> round;
    bool plain_feeds_mtp = false; // a plain step in between also appends to the MTP block's KV cache
    /// How many drafts a round of the CLI may propose (-1: the engine's own limit), from how many tokens are still wanted.
    std::function<int(int remaining)> cli_cap;
    std::function<void()> cli_profile;          // --profile: one line per round, or empty
    std::function<std::string()> cli_suffix;    // more statistics behind the CLI's line, or empty
};

/// Drafting with the trunk's own MTP block.
SpecMode mtp_mode(TrunkEngine& eng);

std::vector<int32_t> prompt_tokens(const RunOptions& o);
int run_bench(TrunkEngine& eng, const RunOptions& o);
int run_cli(TrunkEngine& eng, const SpecMode* spec, const RunOptions& o);
/// `info`: the engine's INFO line, without the newline.
int run_serve(TrunkEngine& eng, const SpecMode* spec, const std::string& info);

}  // namespace strata::qwen35_common

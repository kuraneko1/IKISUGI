// src/qwen35_common/qwen35_driver.cu - see qwen35_driver.hpp.
#include "qwen35_driver.hpp"

#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>

namespace strata::qwen35_common {

namespace K = strata::kernels;
#define CK(x) QWEN35_CK(x)

// ---- the command line

std::string Args::value() {
    if (i_ + 1 >= argc_) {
        std::fprintf(stderr, "%s: missing arg for %s\n", prog(), name_.c_str());
        std::exit(2);
    }
    return argv_[++i_];
}

template <typename F>
static auto number(const std::string& name, const std::string& v, F&& f) -> decltype(f(v, (size_t*) nullptr)) {
    try {
        size_t used = 0;
        const auto r = f(v, &used);
        if (used == v.size()) return r;
    } catch (const std::exception&) {
    }
    std::fprintf(stderr, "%s: %s: '%s' is not a number it takes\n", prog(), name.c_str(), v.c_str());
    std::exit(2);
}

int Args::value_int() {
    return number(name_, value(), [](const std::string& s, size_t* n) { return std::stoi(s, n); });
}
float Args::value_float() {
    return number(name_, value(), [](const std::string& s, size_t* n) { return std::stof(s, n); });
}
uint64_t Args::value_u64() {
    return number(name_, value(), [](const std::string& s, size_t* n) { return (uint64_t) std::stoull(s, n); });
}

bool parse_common_option(const std::string& a, Args& args, RunOptions& o) {
    if (a == "-m" || a == "--model" || a == "--native") o.model_path = args.value();
    else if (a == "--no-cuda-graph") o.no_cuda_graph = true;
    else if (a == "--draft-vocab") o.load.draft_vocab = args.value_int();
    else if (a == "--draft-vocab-file") o.load.draft_vocab_file = args.value();
    else if (a == "--mtp") o.use_mtp = true;
    else if (a == "--mtp-k") { o.use_mtp = true; o.max_drafts = std::clamp(args.value_int(), 1, kSpecMaxDrafts); }
    else if (a == "--mtp-kv-q8") { o.mtp_k_fmt = kMtpKvQ8_0; o.mtp_v_fmt = kMtpKvQ8_0; }
    else if (a == "--mtp-kv-k8v4") { o.mtp_k_fmt = kMtpKvQ8_0; o.mtp_v_fmt = kMtpKvQ4_0; }
    else if (a == "--mtp-kv-q4") { o.mtp_k_fmt = kMtpKvQ4_0; o.mtp_v_fmt = kMtpKvQ4_0; }
    else if (a == "--mtp-kv-fp16") { o.mtp_k_fmt = kMtpKvFp16; o.mtp_v_fmt = kMtpKvFp16; }
    else if (a == "--tokens") o.tokens_str = args.value();
    else if (a == "--tokens-file") o.tokens_file = args.value();
    else if (a == "-n" || a == "--n") o.n_gen = args.value_int();
    else if (a == "--ctx" || a == "--max-context") o.ctx = args.value_int();
    else if (a == "--serve") o.serve = true;
    else if (a == "--chunk") { o.chunk = args.value_int(); o.chunk_explicit = true; }
    else if (a == "--bench-pp") o.bench_pp = args.value_int();
    else if (a == "--bench-tg") o.bench_tg = args.value_int();
    else if (a == "--gemm-t") o.gemm_t = args.value_int();
    else if (a == "--profile") o.do_profile = true;
    else if (a == "--profile-detail") { o.do_profile_detail = true; o.do_profile = true; }
    else if (a == "--hmma") o.use_hmma = true;
    else if (a == "--no-adaptive-spec") o.adaptive_spec = false;
    else if (a == "--fast-multi") o.fast_multi = true;
    else if (a == "--max-drafts") o.max_drafts = std::clamp(args.value_int(), 1, kSpecMaxDrafts);
    else if (a == "--draft-thresh") o.draft_thresh = args.value_float();
    else if (a == "--temperature" || a == "--temp") o.sample.temperature = args.value_float();
    else if (a == "--top-p") o.sample.top_p = args.value_float();
    else if (a == "--top-k") o.sample.top_k = args.value_int();
    else if (a == "--min-p") o.sample.min_p = args.value_float();
    else if (a == "--penalty-repeat" || a == "--repeat-penalty") o.sample.penalty_repeat = args.value_float();
    else if (a == "--penalty-freq") o.sample.penalty_freq = args.value_float();
    else if (a == "--penalty-present") o.sample.penalty_present = args.value_float();
    else if (a == "--penalty-last-n") o.sample.penalty_last_n = args.value_int();
    else if (a == "--seed") { o.sample.seed = args.value_u64(); o.sample.has_seed = true; }
    else if (a == "--dump-logits") o.dump_logits = args.value();
    else if (a == "-h" || a == "--help") o.help = true;
    else return false;
    return true;
}

void apply_options(const RunOptions& o, TrunkEngine& eng) {
    // Enable Volta (sm_70) interleaved MMVQ lookup tables by default (-4% to -5.4% verify latency, bit-exact);
    // overwrite=0 preserves explicit user overrides such as STRATA_SM70_TABLE=0.
#if defined(_WIN32)
    if (std::getenv("STRATA_SM70_TABLE") == nullptr) _putenv_s("STRATA_SM70_TABLE", "1");
#else
    setenv("STRATA_SM70_TABLE", "1", 0);
#endif
    if (const char* v = std::getenv("STRATA_B6_MMVQ_ROWS")) K::native_mmvq_set_b6_rows(std::atoi(v));
    else K::native_mmvq_set_b6_rows(1);
    if (o.fast_multi) K::native_mmvq_set_multi_exact(false);
    eng.gemm_t = std::min(o.gemm_t, TrunkEngine::kMaxMmvqT);
    eng.do_profile = o.do_profile;
    eng.do_profile_detail = o.do_profile_detail;
    eng.use_hmma_verify = o.use_hmma;
    eng.max_drafts = o.max_drafts;
    eng.draft_thresh = o.draft_thresh;
    eng.adaptive_spec = o.adaptive_spec;
    eng.mtp_k_fmt = o.mtp_k_fmt;
    eng.mtp_v_fmt = o.mtp_v_fmt;
    if (o.do_profile_detail || o.no_cuda_graph) eng.use_cuda_graph = false;
}

static std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(number("--tokens", item, [](const std::string& t, size_t* n) { return std::stoi(t, n); }));
    }
    return out;
}

std::vector<int32_t> prompt_tokens(const RunOptions& o) {
    if (o.tokens_file.empty()) return parse_ids(o.tokens_str);
    std::ifstream ifs(o.tokens_file);
    if (!ifs) {
        std::fprintf(stderr, "%s: cannot open --tokens-file %s\n", prog(), o.tokens_file.c_str());
        std::exit(1);
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    for (char& c : content) {
        if (c == ',' || c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    std::vector<int32_t> out;
    std::istringstream iss(content);
    int32_t id = 0;
    while (iss >> id) out.push_back(id);
    return out;
}

// ---- the fallback to plain decoding while speculation does not pay

namespace {

struct SpecBackoff {
    double plain_ms_tok = 0.0;
    bool plain_calibrated = false;
    int bad_streak = 0;
    int backoff_steps = 8;
    int plain_rem = 0;
    int plain_fallback_toks = 0;

    void record_plain(double pms) {
        plain_ms_tok = plain_calibrated ? (0.85 * plain_ms_tok + 0.15 * pms) : pms;
        plain_calibrated = true;
        ++plain_fallback_toks;
        --plain_rem;
    }

    void record_spec(double round_ms, int n_emitted, double est_ver_ms, double plain_prior_ms = 25.0) {
        const double ref = plain_calibrated ? plain_ms_tok : std::max(plain_prior_ms, est_ver_ms * 0.78);
        const double spec_ms_tok = round_ms / (double) std::max(1, n_emitted);
        if (spec_ms_tok > ref * 1.03) {
            if (++bad_streak >= 3) {
                plain_rem = backoff_steps;
                backoff_steps = std::min(backoff_steps * 2, 256);
                bad_streak = 0;
            }
        } else {
            bad_streak = 0;
            backoff_steps = 8;
        }
    }
};

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/// One generation in progress: the token history the penalties read, and the plain and speculative steps over it.
struct Generation {
    TrunkEngine& eng;
    const SpecMode* spec;
    const SampleParams& sp;
    uint64_t seed;
    std::vector<int32_t>& hist;   // what the model has seen: the prompt and every generated token but the last
    size_t pen_base;
    SpecBackoff bo;

    const SampleParams* sample() const { return sp.active() ? &sp : nullptr; }
    const int32_t* tail() const { return hist.data() + pen_base; }
    int64_t tail_n() const { return (int64_t) (hist.size() - pen_base); }

    int32_t plain(int32_t tok) {
        const int32_t next = sp.active() ? eng.decode_one_sampled(tok, sp, seed, tail(), tail_n()) : eng.decode_one(tok);
        return next;
    }

    /// A plain step in a speculative generation.
    int32_t plain_between(int32_t prev, bool record) {
        const auto t0 = Clock::now();
        const int prev_pos = eng.pos;
        if (spec->plain_feeds_mtp) {
            CK(cudaMemcpyAsync(eng.d_mtp_h_save, eng.d_last_h, (size_t) eng.m->n_embd * 4, cudaMemcpyDeviceToDevice, eng.st));
        }
        const int32_t next = plain(prev);
        hist.push_back(prev);
        if (spec->plain_feeds_mtp) eng.mtp_kv_only(&prev, eng.d_mtp_h_save, 1, prev_pos - 1);
        if (record) bo.record_plain(ms_since(t0));
        return next;
    }

    /// A speculative round; the tokens it produced (the accepted drafts and the next anchor) are appended to `out`.
    int32_t round(int32_t anchor, std::vector<int32_t>& out, int& n_acc, int& n_dr, int cap) {
        const auto t0 = Clock::now();
        const size_t at = out.size();
        const int32_t next = spec->round(anchor, out, n_acc, &n_dr, sample(), seed, tail(), tail_n(), cap);
        const double rms = ms_since(t0);
        hist.push_back(anchor);
        for (int k = 0; k < n_acc && at + (size_t) k < out.size(); ++k) hist.push_back(out[at + (size_t) k]);
        if (eng.adaptive_spec) bo.record_spec(rms, 1 + n_acc, eng.ema_ver_ms[1], 25.0 * eng.ver_cost_scale());
        return next;
    }
};

}  // namespace

SpecMode mtp_mode(TrunkEngine& eng) {
    SpecMode s;
    s.label = "MTP(k=" + std::to_string(eng.max_drafts) + ")";
    s.plain_feeds_mtp = true;
    TrunkEngine* e = &eng;
    s.round = [e](int32_t anchor, std::vector<int32_t>& out, int& n_acc, int* n_dr, const SampleParams* sp, uint64_t seed,
                  const int32_t* pen_tail, int64_t pen_tail_n, int cap) {
        return e->mtp_round(anchor, out, n_acc, n_dr, sp, seed, pen_tail, pen_tail_n, cap);
    };
    s.cli_cap = [e](int) { return std::max(0, e->ctx - e->pos - 1); };
    s.cli_profile = [e] {
        const double R = (double) e->prof_rounds;
        std::fprintf(stderr, "PROFILE/MTP-round: mtp_layer=%.2f ms | head=%.2f ms | verify=%.2f ms | commit+kv=%.2f ms | sum=%.2f ms\n",
                     e->prof_bb_ms / R, e->prof_head_ms / R, e->prof_ver_ms / R, e->prof_com_ms / R,
                     (e->prof_bb_ms + e->prof_head_ms + e->prof_ver_ms + e->prof_com_ms) / R);
    };
    return s;
}

// ---- --bench-pp / --bench-tg

int run_bench(TrunkEngine& eng, const RunOptions& o) {
    if (o.bench_pp > 0) {
        if (o.bench_pp > eng.ctx) {
            std::fprintf(stderr, "%s: --bench-pp %d exceeds --ctx %d\n", prog(), o.bench_pp, eng.ctx);
            return 1;
        }
        std::vector<int32_t> p((size_t) o.bench_pp, 9707);
        const auto t0 = Clock::now();
        eng.prefill(p.data(), (int) p.size(), 0);
        const double sec = ms_since(t0) * 1e-3;
        std::printf("PP %d: %.2f ms (%.1f tok/s)\n", o.bench_pp, sec * 1e3, (double) o.bench_pp / sec);
    }
    if (o.bench_tg == 999) {
        // Measure forward_tokens(verify=true) latency for T = 1, 2, 3, 4, 5, 6
        std::vector<int32_t> p(32, 9707);
        eng.prefill(p.data(), (int) p.size(), eng.pos);
        std::vector<int32_t> cand(6, 9707);
        for (int T : {1, 2, 3, 4, 5, 6}) {
            eng.forward_tokens(cand.data(), T, true, true);
            CK(cudaStreamSynchronize(eng.st));
            const auto t0 = Clock::now();
            for (int r = 0; r < 10; ++r) eng.forward_tokens(cand.data(), T, true, true);
            CK(cudaStreamSynchronize(eng.st));
            const double ms = ms_since(t0) / 10.0;
            std::printf("VERIFY_T=%d: %.2f ms (%.2f ms/tok if all accepted)\n", T, ms, ms / T);
        }
        return 0;
    }
    if (o.bench_tg > 0) {
        int32_t tok = 9707;
        if (eng.pos == 0) tok = eng.decode_one(tok);
        const int n = std::min(o.bench_tg, eng.ctx - eng.pos);
        const auto t0 = Clock::now();
        for (int i = 0; i < n; ++i) tok = eng.decode_one(tok);
        const double sec = ms_since(t0) * 1e-3;
        std::printf("TG %d (at pos %d): %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
                    n, eng.pos, sec * 1e3, (double) n / sec, sec * 1e3 / n);
    }
    eng.print_profile();
    return 0;
}

// ---- --tokens ... -n N

int run_cli(TrunkEngine& eng, const SpecMode* spec, const RunOptions& o) {
    const std::vector<int32_t> prompt = prompt_tokens(o);
    if (prompt.empty()) {
        std::fprintf(stderr, "%s: the prompt has no token\n", prog());
        return 1;
    }
    if ((int) prompt.size() >= eng.ctx) {
        std::fprintf(stderr, "%s: prompt (%zu) exceeds max_context (%d)\n", prog(), prompt.size(), eng.ctx);
        return 1;
    }
    const SampleParams& sp = o.sample;
    const uint64_t seed = sp.has_seed ? sp.seed : 0x9e3779b97f4a7c15ULL;
    const auto t0 = Clock::now();
    int32_t next_tok = eng.prefill(prompt.data(), (int) prompt.size(), 0);
    std::vector<int32_t> hist = prompt;
    static const bool pen_prompt = K::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
    const size_t pen_base = K::penalty_window_from(hist.size() - 1, pen_prompt);
    if (sp.active()) {
        next_tok = eng.sample_logits_gpu(sp, seed, (uint64_t) (eng.pos - 1), hist.data() + pen_base,
                                         (int64_t) (hist.size() - pen_base), 0, false);
    }
    const double pp_ms = ms_since(t0);

    if (!o.dump_logits.empty()) {
        std::vector<float> hl((size_t) eng.m->vocab_size);
        CK(cudaMemcpy(hl.data(), eng.logits, hl.size() * 4, cudaMemcpyDeviceToHost));
        FILE* fp = std::fopen(o.dump_logits.c_str(), "wb");
        if (fp) {
            std::fwrite(hl.data(), 4, hl.size(), fp);
            std::fclose(fp);
        }
    }

    Generation g{eng, spec, sp, seed, hist, pen_base, {}};
    std::vector<int32_t> gen = {next_tok};
    const auto t1 = Clock::now();
    if (spec) {
        int rounds = 0, total_accept = 0;
        while ((int) gen.size() < o.n_gen && eng.pos < eng.ctx) {
            if (eng.adaptive_spec && g.bo.plain_rem > 0) {
                next_tok = g.plain_between(next_tok, true);
                gen.push_back(next_tok);
                continue;
            }
            int n_acc = 0, n_dr = 0;
            next_tok = g.round(next_tok, gen, n_acc, n_dr, spec->cli_cap ? spec->cli_cap(o.n_gen - (int) gen.size()) : -1);
            ++rounds;
            total_accept += n_acc;
        }
        if (g.bo.plain_fallback_toks > 0) {
            std::fprintf(stderr, "%s: %s adaptive back-off ran %d plain tokens (plain_ema=%.2f ms/tok)\n",
                         prog(), spec->label.c_str(), g.bo.plain_fallback_toks, g.bo.plain_ms_tok);
        }
        if ((int) gen.size() > o.n_gen) gen.resize((size_t) o.n_gen);
        const double tg_ms = ms_since(t1);
        const double mean_tau = rounds > 0 ? (double) (total_accept + rounds) / rounds : 1.0;
        if (eng.do_profile && eng.prof_rounds > 0 && spec->cli_profile) spec->cli_profile();
        std::printf("prompt=%zu (%.1f ms) | %s gen=%zu (%.1f ms, %.2f tok/s) | rounds=%d accepted=%d/%d mean_tau=%.3f%s\n",
                    prompt.size(), pp_ms, spec->label.c_str(), gen.size(), tg_ms,
                    gen.size() > 1 ? (double) (gen.size() - 1) / (tg_ms * 1e-3) : 0.0,
                    rounds, total_accept, eng.total_drafted, mean_tau, spec->cli_suffix ? spec->cli_suffix().c_str() : "");
    } else {
        while ((int) gen.size() < o.n_gen && eng.pos < eng.ctx) {
            const int32_t prev_tok = next_tok;
            next_tok = g.plain(prev_tok);
            hist.push_back(prev_tok);
            gen.push_back(next_tok);
        }
        const double tg_ms = ms_since(t1);
        std::printf("prompt=%zu (%.1f ms) | gen=%zu (%.1f ms, %.2f tok/s)\n",
                    prompt.size(), pp_ms, gen.size(), tg_ms,
                    gen.size() > 1 ? (double) (gen.size() - 1) / (tg_ms * 1e-3) : 0.0);
    }

    std::printf("tokens:");
    for (int32_t id : gen) std::printf(" %d", id);
    std::printf("\n");
    eng.print_profile();
    return 0;
}

// ---- --serve

int run_serve(TrunkEngine& eng, const SpecMode* spec, const std::string& info) {
    const int ctx = eng.ctx;
    std::printf("%s\n", info.c_str());
    std::printf("READY %d\n", ctx);
    std::fflush(stdout);

    auto is_eos_tok = [](int32_t t) -> bool {
        return t == 248046 || t == 248044 || t == 151645 || t == 151643;
    };

    struct StateCheckpoint {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> blob;
    };
    std::vector<int32_t> live_tokens;
    std::deque<StateCheckpoint> snaps;
    constexpr size_t kMaxSnaps = 8;
    const size_t blob_sz = eng.state_blob_bytes();
    auto save_ckpt = [&](const std::vector<int32_t>& toks) {
        if (toks.empty()) return;
        if (!snaps.empty() && snaps.back().tokens.size() == toks.size() && snaps.back().tokens == toks) return;
        if (snaps.size() >= kMaxSnaps) snaps.pop_front();
        snaps.emplace_back();
        snaps.back().tokens = toks;
        snaps.back().blob.resize(blob_sz);
        eng.save_state_blob(snaps.back().blob.data(), (int) toks.size());
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("TEACH ", 0) == 0 || line.rfind("SCORE ", 0) == 0) {
            const bool is_teach = (line[0] == 'T');
            std::istringstream iss(line);
            std::string cmd_kw, lp_path, ph_path;
            int eval_start = 0, spec_id = -1;
            iss >> cmd_kw >> eval_start >> spec_id >> lp_path >> ph_path;
            if (!iss || lp_path.empty() || ph_path.empty()) {
                std::printf("ERR usage: %s <eval_start> <special_id> <logp_path> <pass_h_path> <toks...>\n", cmd_kw.c_str());
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> etoks;
            std::string tok;
            while (iss >> tok) {
                std::stringstream ss(tok);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    if (!item.empty()) etoks.push_back(std::atoi(item.c_str()));
                }
            }
            live_tokens.clear();
            snaps.clear();
            std::string eerr;
            if (is_teach) {
                TrunkEngine::EvalTeachStats st_out;
                if (!eng.eval_teach(etoks.data(), (int) etoks.size(), eval_start, spec_id, lp_path, ph_path, st_out, eerr)) {
                    std::printf("ERR %s\n", eerr.c_str());
                } else {
                    std::printf("EVDONE %d %.6f %.6f %.6f %.2f\n",
                                st_out.n_scored, st_out.nll_mean, st_out.tgt_acc, st_out.spec_logp_mean, st_out.eval_ms);
                }
            } else {
                TrunkEngine::EvalScoreStats st_out;
                if (!eng.eval_score(etoks.data(), (int) etoks.size(), eval_start, spec_id, lp_path, ph_path, st_out, eerr)) {
                    std::printf("ERR %s\n", eerr.c_str());
                } else {
                    std::printf("EVSCORE %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.2f\n",
                                st_out.n_scored, st_out.fkl_mean, st_out.rkl_mean, st_out.top1_agree,
                                st_out.nll_s_mean, st_out.nll_t_mean, st_out.d_spec_mean, st_out.abs_d_spec_mean,
                                st_out.tgt_acc_s, st_out.eval_ms);
                    for (size_t p = 0; p < st_out.pass_rel_l2.size(); ++p) {
                        std::printf("PASS %zu %.6f %.6f\n", p, st_out.pass_rel_l2[p], st_out.pass_cos[p]);
                    }
                }
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line != "GEN") {
            std::printf("ERR unsupported command\n");
            std::fflush(stdout);
            continue;
        }
        std::istringstream iss(line.size() > 4 ? line.substr(4) : "");
        int req_new = 0;
        iss >> req_new;
        SampleParams sp;
        std::vector<int32_t> sprompt;
        std::string tok;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                const std::string k = tok.substr(0, eq);
                const std::string v = tok.substr(eq + 1);
                if (k == "temperature" || k == "temp") sp.temperature = std::stof(v);
                else if (k == "top_p") sp.top_p = std::stof(v);
                else if (k == "top_k") sp.top_k = std::stoi(v);
                else if (k == "min_p") sp.min_p = std::stof(v);
                else if (k == "penalty_repeat" || k == "repeat_penalty") sp.penalty_repeat = std::stof(v);
                else if (k == "penalty_freq") sp.penalty_freq = std::stof(v);
                else if (k == "penalty_present") sp.penalty_present = std::stof(v);
                else if (k == "penalty_last_n") sp.penalty_last_n = std::stoi(v);
                else if (k == "pen_from") sp.pen_from = std::stoi(v);
                else if (k == "seed") { sp.seed = std::stoull(v); sp.has_seed = true; }
                continue;
            }
            std::stringstream ss(tok);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) sprompt.push_back(std::atoi(item.c_str()));
            }
        }
        std::random_device rd;
        uint64_t req_seed = sp.has_seed ? sp.seed : (((uint64_t) rd() << 32) ^ (uint64_t) rd());
        if (req_seed == 0) req_seed = 0x9e3779b97f4a7c15ULL;
        if (sprompt.empty()) {
            std::printf("DONE 0 0 0 0 stop\n");
            std::fflush(stdout);
            continue;
        }
        if ((int) sprompt.size() >= ctx) {
            std::printf("ERR prompt (%zu) exceeds max_context (%d)\n", sprompt.size(), ctx);
            std::fflush(stdout);
            continue;
        }
        const int n_p = (int) sprompt.size();
        const int room = ctx - n_p - 1;
        const int limit = (req_new > 0) ? std::min(req_new, room) : room;

        // the longest checkpoint that is a strict prefix of the prompt and of what the KV cache holds
        int reuse = 0;
        const StateCheckpoint* best_cp = nullptr;
        for (const auto& cp : snaps) {
            const size_t cl = cp.tokens.size();
            if (cl == 0 || cl >= sprompt.size() || cl > live_tokens.size()) continue;
            if ((int) cl <= reuse) continue;
            if (std::memcmp(cp.tokens.data(), sprompt.data(), cl * sizeof(int32_t)) == 0 &&
                std::memcmp(cp.tokens.data(), live_tokens.data(), cl * sizeof(int32_t)) == 0) {
                reuse = (int) cl;
                best_cp = &cp;
            }
        }
        if (best_cp) {
            eng.restore_state_blob(best_cp->blob.data(), reuse);
            live_tokens.resize((size_t) reuse);
            if (eng.m->mtp.loaded && reuse > 0 && reuse < n_p) {
                eng.mtp_kv_only(sprompt.data() + reuse, eng.d_last_h, 1, reuse - 1);
            }
            std::printf("RESUME %d\n", reuse);
            std::fflush(stdout);
        } else {
            eng.reset();
            live_tokens.clear();
            snaps.clear();
        }
        eng.reset_spec_alpha();
        const int fresh = n_p - reuse;
        const auto t_pp0 = Clock::now();
        // "PP <position> <prompt> <ms> <tok/s>" after every chunk; the rate counts from where this slice began
        auto report = [&](int start) {
            return [&, start](int done) {
                const double el_ms = ms_since(t_pp0);
                std::printf("PP %d %d %.0f %.1f\n", start + done, n_p, el_ms, (double) done / std::max(1e-6, el_ms * 1e-3));
                std::fflush(stdout);
            };
        };
        int split_pre = -1;
        for (int k = n_p - 1; k >= reuse + 1 && k >= n_p - 12; --k) {
            if (sprompt[(size_t) k] == 248045) { split_pre = k; break; }
        }
        int32_t next_tok = 0;
        if (split_pre > reuse && split_pre < n_p) {
            eng.prefill_silent(sprompt.data() + reuse, split_pre - reuse, reuse, report(reuse));
            live_tokens.insert(live_tokens.end(), sprompt.begin() + reuse, sprompt.begin() + split_pre);
            save_ckpt(live_tokens);
            next_tok = eng.prefill(sprompt.data() + split_pre, n_p - split_pre, split_pre, report(split_pre));
            live_tokens.insert(live_tokens.end(), sprompt.begin() + split_pre, sprompt.end());
        } else {
            next_tok = eng.prefill(sprompt.data() + reuse, fresh, reuse, report(reuse));
            live_tokens.insert(live_tokens.end(), sprompt.begin() + reuse, sprompt.end());
        }
        static const bool pen_prompt = K::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
        size_t pen_base = K::penalty_window_from(live_tokens.size() > 0 ? live_tokens.size() - 1 : 0, pen_prompt);
        if (sp.pen_from >= 0 && !pen_prompt) pen_base = std::min<size_t>(pen_base, (size_t) sp.pen_from);
        if (sp.active()) {
            next_tok = eng.sample_logits_gpu(sp, req_seed, (uint64_t) (eng.pos - 1), live_tokens.data() + pen_base,
                                             (int64_t) (live_tokens.size() - pen_base), 0, false);
        }
        const double pp_ms = ms_since(t_pp0);
        save_ckpt(live_tokens);

        const auto t_tg0 = Clock::now();
        int emitted = 0;
        int req_draft_accepted = 0;
        int req_draft_offered = 0;
        const char* finish = "length";
        auto emit_tok = [&](int32_t t) -> bool {
            std::printf("T %d\n", (int) t);
            std::fflush(stdout);
            ++emitted;
            if (is_eos_tok(t)) { finish = "stop"; return false; }
            return emitted < limit;
        };

        if (limit > 0 && emit_tok(next_tok)) {
            Generation g{eng, spec, sp, req_seed, live_tokens, pen_base, {}};
            std::vector<int32_t> tmp_gen;
            while (emitted < limit) {
                if (!spec) {
                    const int32_t prev_tok = next_tok;
                    next_tok = g.plain(prev_tok);
                    live_tokens.push_back(prev_tok);
                    if (!emit_tok(next_tok)) break;
                    continue;
                }
                const int rem_draft = std::max(0, limit - emitted - 1);
                if (rem_draft == 0 || (eng.adaptive_spec && g.bo.plain_rem > 0)) {
                    next_tok = g.plain_between(next_tok, rem_draft > 0);
                    if (!emit_tok(next_tok)) break;
                    continue;
                }
                tmp_gen.clear();
                int n_acc = 0, n_dr = 0;
                next_tok = g.round(next_tok, tmp_gen, n_acc, n_dr, rem_draft);
                req_draft_accepted += n_acc;
                req_draft_offered += n_dr;
                bool cont = true;
                for (int32_t t : tmp_gen) {
                    if (!emit_tok(t)) { cont = false; break; }
                }
                if (!cont) break;
            }
        }
        save_ckpt(live_tokens);
        const double tg_ms = ms_since(t_tg0);
        std::printf("DONE %d %d %.2f %.2f %s %d %d %d 0 0 0 0 0.0 %d\n",
                    emitted, n_p, pp_ms, tg_ms, finish, req_draft_accepted, req_draft_offered, reuse, fresh);
        std::fflush(stdout);
    }
    eng.print_profile();
    return 0;
}

}  // namespace strata::qwen35_common

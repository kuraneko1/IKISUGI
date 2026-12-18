#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::mistral5 {

// FP4 E2M1 LUT (16 entries).
alignas(64) inline constexpr float kMxfp4LutF32[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// 2x-scaled int8 LUT for AVX2 vpshufb decoding (multiply by 0.5f in scale).
alignas(32) inline constexpr int8_t kMxfp4Lut2xI8[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline float ue8m0_to_f32(uint8_t e) {
    // OCP/ggml E8M0: byte 0 encodes 2^-127 (subnormal 0x00400000), not zero.
    if (e == 0) {
        uint32_t u = 0x00400000u;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    if (e == 255) return 0.0f; // match GPU safety guard for invalid scale byte
    uint32_t u = (uint32_t)e << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float clamp_sqrelu_host(float v, float clamp_scale) {
    if (clamp_scale > 0.0f) v = clamp_scale * std::tanh(v / clamp_scale);
    return v > 0.0f ? v * v : 0.0f;
}

// 32-byte-aligned, uninitialized buffer for hot CPU dot-product storage.
template <typename T, size_t Align>
struct AlignedUninitBuffer {
    T* p_ = nullptr;
    size_t n_ = 0;
    AlignedUninitBuffer() = default;
    ~AlignedUninitBuffer() {
        if (p_) ::operator delete[](static_cast<void*>(p_), std::align_val_t(Align));
    }
    AlignedUninitBuffer(const AlignedUninitBuffer&) = delete;
    AlignedUninitBuffer& operator=(const AlignedUninitBuffer&) = delete;
    void ensure(size_t n) {
        if (n == 0 || n <= n_) return;
        if (p_) ::operator delete[](static_cast<void*>(p_), std::align_val_t(Align));
        p_ = static_cast<T*>(::operator new[](n * sizeof(T), std::align_val_t(Align)));
        n_ = n;
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    size_t size() const { return n_; }
};

// SoA Q8 tensor: row-major [scale: nb floats][qs: nb * 32 int8]. Each row's qs starts on a 32B
// boundary, so AVX2 loads use aligned _mm256_load_si256 with the same 36 bytes per block.
struct Q8Tensor {
    int nb_ = 0;
    AlignedUninitBuffer<float, 32> scales_;
    AlignedUninitBuffer<int8_t, 32> qs_;

    void ensure(int rows, int cols) {
        const int nb = cols >> 5;
        const size_t need_blocks = (size_t)rows * (size_t)nb;
        if (need_blocks > scales_.size()) {
            scales_.ensure(need_blocks);
            qs_.ensure(need_blocks * 32u);
        }
        nb_ = nb;
    }
    float* scales(int row) { return scales_.data() + (size_t)row * (size_t)nb_; }
    const float* scales(int row) const { return scales_.data() + (size_t)row * (size_t)nb_; }
    int8_t* qs(int row) { return qs_.data() + (size_t)row * (size_t)nb_ * 32u; }
    const int8_t* qs(int row) const { return qs_.data() + (size_t)row * (size_t)nb_ * 32u; }
};

// Quantize float x[cols] (cols multiple of 32) into SoA scales[nb] + qs[nb*32].
inline void quantize_f32_to_q8(const float* __restrict__ x, float* __restrict__ scales,
                               int8_t* __restrict__ qs, int cols) {
    const int nb = cols >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (size_t)b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        scales[b] = d;
        int8_t* qd = qs + (size_t)b * 32;
        for (int i = 0; i < 32; ++i) {
            int v = (int)std::lrintf(xb[i] * id);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qd[i] = (int8_t)v;
        }
    }
}

// Fast AVX2 INT8xINT8 dot product of RT MXFP4 rows against one SoA Q8 row.
// The Q8 input is loaded once per block and reused across all RT rows; per-row arithmetic order
// (scale multiply, per-block FMA, horizontal reduction) is identical to the single-row kernel.
template <int RT>
inline void mxfp4_dot_rows_q8_cpu(const uint8_t* __restrict__ rows,
                                  size_t row_stride,
                                  const float* __restrict__ xscales,
                                  const int8_t* __restrict__ xqs,
                                  int cols,
                                  bool split_half,
                                  float* __restrict__ out) {
    const int nb = cols >> 5;
#if defined(__AVX2__)
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kMxfp4Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[RT];
    const uint8_t* rp[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        acc[r] = _mm256_setzero_ps();
        rp[r] = rows + (size_t)r * row_stride;
    }

    if (!split_half) {
        for (int b = 0; b < nb; ++b) {
            const __m256i x256 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xqs + (size_t)b * 32u));
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint8_t e = rp[r][0];
                const float dw = ue8m0_to_f32(e) * 0.5f;
                const float d = dw * xscales[b];
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[r] + 1));
                const __m128i lo_v = _mm_shuffle_epi8(lut128, _mm_and_si128(raw, mask0f));
                const __m128i hi_v = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m128i p0 = _mm_unpacklo_epi8(lo_v, hi_v);
                const __m128i p1 = _mm_unpackhi_epi8(lo_v, hi_v);
                const __m256i w256 = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1);
                const __m256i aw = _mm256_sign_epi8(w256, w256);
                const __m256i sx = _mm256_sign_epi8(x256, w256);
                const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32), acc[r]);
                rp[r] += 17;
            }
        }
    } else {
        for (int b = 0; b < nb; ++b) {
            const __m256i x256 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xqs + (size_t)b * 32u));
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint8_t e = rp[r][0];
                const float dw = ue8m0_to_f32(e) * 0.5f;
                const float d = dw * xscales[b];
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp[r] + 1));
                const __m128i lo_v = _mm_shuffle_epi8(lut128, _mm_and_si128(raw, mask0f));
                const __m128i hi_v = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m256i w256 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_v), hi_v, 1);
                const __m256i aw = _mm256_sign_epi8(w256, w256);
                const __m256i sx = _mm256_sign_epi8(x256, w256);
                const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
                const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p32), acc[r]);
                rp[r] += 17;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        __m128 lo4 = _mm256_castps256_ps128(acc[r]);
        __m128 hi4 = _mm256_extractf128_ps(acc[r], 1);
        __m128 s4 = _mm_add_ps(lo4, hi4);
        __m128 shuf = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, shuf);
        shuf = _mm_movehl_ps(shuf, s2);
        out[r] = _mm_cvtss_f32(_mm_add_ss(s2, shuf));
    }
#else
    for (int r = 0; r < RT; ++r) {
        const uint8_t* row = rows + (size_t)r * row_stride;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float d = ue8m0_to_f32(row[0]) * xscales[b];
            const int8_t* xq = xqs + (size_t)b * 32u;
            int32_t s = 0;
            if (!split_half) {
                for (int j = 0; j < 16; ++j) {
                    uint8_t q = row[1 + j];
                    s += (int32_t)kMxfp4Lut2xI8[q & 0x0F] * (int32_t)xq[2 * j] +
                         (int32_t)kMxfp4Lut2xI8[q >> 4]   * (int32_t)xq[2 * j + 1];
                }
            } else {
                for (int j = 0; j < 16; ++j) {
                    uint8_t q = row[1 + j];
                    s += (int32_t)kMxfp4Lut2xI8[q & 0x0F] * (int32_t)xq[j] +
                         (int32_t)kMxfp4Lut2xI8[q >> 4]   * (int32_t)xq[j + 16];
                }
            }
            acc += (d * 0.5f) * (float)s;
            row += 17;
        }
        out[r] = acc;
    }
#endif
}

inline float mxfp4_dot_row_q8_cpu(const uint8_t* __restrict__ row,
                                  const Q8Tensor& xq,
                                  int qrow,
                                  int cols,
                                  bool split_half) {
    float out[1];
    mxfp4_dot_rows_q8_cpu<1>(row, 0, xq.scales(qrow), xq.qs(qrow), cols, split_half, out);
    return out[0];
}

// Compute dot product of one MXFP4 row (packed as 17B blocks: [1B UE8M0][16B nibbles])
// against float x[cols]. cols must be a multiple of 32.
inline float mxfp4_dot_row_cpu(const uint8_t* __restrict__ row,
                               const float* __restrict__ x,
                               int cols,
                               bool split_half) {
    const int nb = cols >> 5;
#if defined(__AVX2__)
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kMxfp4Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    if (!split_half) {
        // OCP interleaved packing: byte j holds lo = elem[2*j], hi = elem[2*j+1].
        for (int b = 0; b < nb; ++b) {
            const uint8_t e = row[0];
            const float d = ue8m0_to_f32(e) * 0.5f;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 1));
            const __m128i lo_n = _mm_and_si128(raw, mask0f);
            const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            const __m128i lo_v = _mm_shuffle_epi8(lut128, lo_n);
            const __m128i hi_v = _mm_shuffle_epi8(lut128, hi_n);
            // Interleave lo and hi -> 32 int8 values in order [0..31]
            const __m128i p0 = _mm_unpacklo_epi8(lo_v, hi_v); // [0..15]
            const __m128i p1 = _mm_unpackhi_epi8(lo_v, hi_v); // [16..31]

            const float* xb = x + (size_t)b * 32;
            __m256 bsum0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p0)),
                                         _mm256_loadu_ps(xb + 0));
            __m256 bsum1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p0, 8))),
                                         _mm256_loadu_ps(xb + 8));
            bsum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p1)),
                                    _mm256_loadu_ps(xb + 16), bsum0);
            bsum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p1, 8))),
                                    _mm256_loadu_ps(xb + 24), bsum1);

            const __m256 vd = _mm256_set1_ps(d);
            acc0 = _mm256_fmadd_ps(vd, bsum0, acc0);
            acc1 = _mm256_fmadd_ps(vd, bsum1, acc1);
            row += 17;
        }
    } else {
        // GGML split-half packing: byte j holds lo = elem[j], hi = elem[j+16].
        for (int b = 0; b < nb; ++b) {
            const uint8_t e = row[0];
            const float d = ue8m0_to_f32(e) * 0.5f;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 1));
            const __m128i lo_v = _mm_shuffle_epi8(lut128, _mm_and_si128(raw, mask0f));
            const __m128i hi_v = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));

            const float* xb = x + (size_t)b * 32;
            __m256 bsum0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_v)),
                                         _mm256_loadu_ps(xb + 0));
            __m256 bsum1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_v, 8))),
                                         _mm256_loadu_ps(xb + 8));
            bsum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_v)),
                                    _mm256_loadu_ps(xb + 16), bsum0);
            bsum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_v, 8))),
                                    _mm256_loadu_ps(xb + 24), bsum1);

            const __m256 vd = _mm256_set1_ps(d);
            acc0 = _mm256_fmadd_ps(vd, bsum0, acc0);
            acc1 = _mm256_fmadd_ps(vd, bsum1, acc1);
            row += 17;
        }
    }
    __m256 sum8 = _mm256_add_ps(acc0, acc1);
    __m128 lo4 = _mm256_castps256_ps128(sum8);
    __m128 hi4 = _mm256_extractf128_ps(sum8, 1);
    __m128 s4 = _mm_add_ps(lo4, hi4);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    shuf = _mm_movehl_ps(shuf, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, shuf));
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = ue8m0_to_f32(row[0]);
        const float* xb = x + (size_t)b * 32;
        float s = 0.0f;
        if (!split_half) {
            for (int j = 0; j < 16; ++j) {
                uint8_t q = row[1 + j];
                s += kMxfp4LutF32[q & 0x0F] * xb[2 * j] + kMxfp4LutF32[q >> 4] * xb[2 * j + 1];
            }
        } else {
            for (int j = 0; j < 16; ++j) {
                uint8_t q = row[1 + j];
                s += kMxfp4LutF32[q & 0x0F] * xb[j] + kMxfp4LutF32[q >> 4] * xb[j + 16];
            }
        }
        acc += d * s;
        row += 17;
    }
    return acc;
#endif
}

// Strata-style low-latency CPU expert pool with async submit + wait for Shortcut MoE overlap.
// Phase 2 upgrade:
//   - Row-tiled W1 (512 rows/tile) + W2 (192 rows/tile) eliminates 2x tail imbalance on 4 cores.
//   - Multi-token expert batching groups duplicate expert blobs during prefill (T > 1) so each
//     3.19 MiB expert is streamed from DRAM only once per chunk.
class Mxfp4CpuPool {
public:
    struct Job {
        const uint8_t* blob = nullptr; // [w1 (FE * (LD/32) * 17) | w2 (LD * (FE/32) * 17)]
        const float* latent = nullptr; // [LD]
        float* out = nullptr;          // [LD]
        float weight = 1.0f;
    };

private:
    struct Group {
        const uint8_t* blob = nullptr;
        int start = 0;
        int count = 0;
    };

    static constexpr int kTileW1 = 512;
    static constexpr int kTileW2 = 192;

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::atomic<bool> stop_{false};

    std::vector<Job> sorted_jobs_;
    std::vector<Group> groups_;
    AlignedUninitBuffer<float, 32> h_all_; // [n_jobs * FE]
    Q8Tensor lat_q8_;                      // [n_jobs * (LD/32)]
    Q8Tensor h_q8_;                        // [n_jobs * (FE/32)]
    int n_jobs_ = 0;
    int n_groups_ = 0;
    int tiles_per_w1_ = 0;
    int tiles_per_w2_ = 0;
    int total_w1_tasks_ = 0;
    int total_w2_tasks_ = 0;
    int LD_ = 768;
    int FE_ = 4096;
    float clamp_scale_ = 16.0f;
    bool split_half_ = false;

    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> next_w1_{0};
    std::atomic<int> w1_done_{0};
    std::atomic<int> next_hq_{0};
    std::atomic<int> hq_done_{0};
    std::atomic<int> next_w2_{0};
    std::atomic<int> completed_workers_{0};
    int active_workers_ = 0;
    bool busy_ = false;

    static void spin_wait_barrier(std::atomic<int>& counter, int target) {
        counter.fetch_add(1, std::memory_order_acq_rel);
        for (int sp = 0; counter.load(std::memory_order_acquire) < target; ++sp) {
            if (sp < 256) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
    }

    void worker_loop(int /*tid*/) {
        uint64_t seen_epoch = 0;
        while (true) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen_epoch) {
                bool woke = false;
                for (int sp = 0; sp < 400; ++sp) {
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen_epoch) { woke = true; break; }
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
                if (!woke) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_work_.wait(lk, [&]() { return stop_.load(std::memory_order_acquire) || epoch_.load(std::memory_order_acquire) != seen_epoch; });
                    if (stop_.load(std::memory_order_acquire)) return;
                    cur = epoch_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_epoch = cur;

            const size_t w1_row_bytes = (size_t)(LD_ / 32) * 17;
            const size_t w2_row_bytes = (size_t)(FE_ / 32) * 17;
            const size_t w1_bytes = (size_t)FE_ * w1_row_bytes;

            // Phase 1: W1 row tiles using AVX2 Q8xMXFP4 INT8 dot product
            while (true) {
                int task = next_w1_.fetch_add(1, std::memory_order_relaxed);
                if (task >= total_w1_tasks_) break;
                int g_idx = task / tiles_per_w1_;
                int tile = task % tiles_per_w1_;
                int r0 = tile * kTileW1;
                int r1 = std::min(FE_, r0 + kTileW1);
                const Group& grp = groups_[(size_t)g_idx];
                const uint8_t* w1 = grp.blob;

                if (grp.count == 1) {
                    const float* xsc = lat_q8_.scales(grp.start);
                    const int8_t* xq = lat_q8_.qs(grp.start);
                    float* h = h_all_.data() + (size_t)grp.start * FE_;
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        float vals[4];
                        mxfp4_dot_rows_q8_cpu<4>(w1 + (size_t)r * w1_row_bytes, w1_row_bytes,
                                                 xsc, xq, LD_, split_half_, vals);
                        h[(size_t)r + 0] = clamp_sqrelu_host(vals[0], clamp_scale_);
                        h[(size_t)r + 1] = clamp_sqrelu_host(vals[1], clamp_scale_);
                        h[(size_t)r + 2] = clamp_sqrelu_host(vals[2], clamp_scale_);
                        h[(size_t)r + 3] = clamp_sqrelu_host(vals[3], clamp_scale_);
                    }
                    for (; r < r1; ++r) {
                        const float v = mxfp4_dot_row_q8_cpu(w1 + (size_t)r * w1_row_bytes,
                                                             lat_q8_, grp.start, LD_, split_half_);
                        h[(size_t)r] = clamp_sqrelu_host(v, clamp_scale_);
                    }
                } else {
                    for (int k = 0; k < grp.count; ++k) {
                        const int j = grp.start + k;
                        const float* xsc = lat_q8_.scales(j);
                        const int8_t* xq = lat_q8_.qs(j);
                        float* h = h_all_.data() + (size_t)j * FE_;
                        int r = r0;
                        for (; r + 4 <= r1; r += 4) {
                            float vals[4];
                            mxfp4_dot_rows_q8_cpu<4>(w1 + (size_t)r * w1_row_bytes, w1_row_bytes,
                                                     xsc, xq, LD_, split_half_, vals);
                            h[(size_t)r + 0] = clamp_sqrelu_host(vals[0], clamp_scale_);
                            h[(size_t)r + 1] = clamp_sqrelu_host(vals[1], clamp_scale_);
                            h[(size_t)r + 2] = clamp_sqrelu_host(vals[2], clamp_scale_);
                            h[(size_t)r + 3] = clamp_sqrelu_host(vals[3], clamp_scale_);
                        }
                        for (; r < r1; ++r) {
                            const float v = mxfp4_dot_row_q8_cpu(w1 + (size_t)r * w1_row_bytes,
                                                                 lat_q8_, j, LD_, split_half_);
                            h[(size_t)r] = clamp_sqrelu_host(v, clamp_scale_);
                        }
                    }
                }
            }

            // Yielding barrier between Phase 1 (W1) and Phase 1b (quantize h -> Q8)
            spin_wait_barrier(w1_done_, active_workers_);

            // Phase 1b: Quantize each job's h[FE] -> Q8 once across threads
            while (true) {
                int j = next_hq_.fetch_add(1, std::memory_order_relaxed);
                if (j >= n_jobs_) break;
                quantize_f32_to_q8(h_all_.data() + (size_t)j * FE_,
                                   h_q8_.scales(j), h_q8_.qs(j), FE_);
            }
            spin_wait_barrier(hq_done_, active_workers_);

            // Phase 2: W2 row tiles using AVX2 Q8xMXFP4 INT8 dot product
            while (true) {
                int task = next_w2_.fetch_add(1, std::memory_order_relaxed);
                if (task >= total_w2_tasks_) break;
                int g_idx = task / tiles_per_w2_;
                int tile = task % tiles_per_w2_;
                int r0 = tile * kTileW2;
                int r1 = std::min(LD_, r0 + kTileW2);
                const Group& grp = groups_[(size_t)g_idx];
                const uint8_t* w2 = grp.blob + w1_bytes;

                if (grp.count == 1) {
                    const Job& job = sorted_jobs_[(size_t)grp.start];
                    const float* xsc = h_q8_.scales(grp.start);
                    const int8_t* xq = h_q8_.qs(grp.start);
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        float vals[4];
                        mxfp4_dot_rows_q8_cpu<4>(w2 + (size_t)r * w2_row_bytes, w2_row_bytes,
                                                 xsc, xq, FE_, split_half_, vals);
                        job.out[r + 0] = vals[0] * job.weight;
                        job.out[r + 1] = vals[1] * job.weight;
                        job.out[r + 2] = vals[2] * job.weight;
                        job.out[r + 3] = vals[3] * job.weight;
                    }
                    for (; r < r1; ++r) {
                        const float v = mxfp4_dot_row_q8_cpu(w2 + (size_t)r * w2_row_bytes,
                                                             h_q8_, grp.start, FE_, split_half_);
                        job.out[r] = v * job.weight;
                    }
                } else {
                    for (int k = 0; k < grp.count; ++k) {
                        const int j = grp.start + k;
                        const Job& job = sorted_jobs_[(size_t)j];
                        const float* xsc = h_q8_.scales(j);
                        const int8_t* xq = h_q8_.qs(j);
                        int r = r0;
                        for (; r + 4 <= r1; r += 4) {
                            float vals[4];
                            mxfp4_dot_rows_q8_cpu<4>(w2 + (size_t)r * w2_row_bytes, w2_row_bytes,
                                                     xsc, xq, FE_, split_half_, vals);
                            job.out[r + 0] = vals[0] * job.weight;
                            job.out[r + 1] = vals[1] * job.weight;
                            job.out[r + 2] = vals[2] * job.weight;
                            job.out[r + 3] = vals[3] * job.weight;
                        }
                        for (; r < r1; ++r) {
                            const float v = mxfp4_dot_row_q8_cpu(w2 + (size_t)r * w2_row_bytes,
                                                                 h_q8_, j, FE_, split_half_);
                            job.out[r] = v * job.weight;
                        }
                    }
                }
            }

            if (completed_workers_.fetch_add(1, std::memory_order_acq_rel) + 1 == active_workers_) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

public:
    explicit Mxfp4CpuPool(int n_threads) {
        if (n_threads <= 0) {
            int hw = (int)std::thread::hardware_concurrency();
            n_threads = hw > 1 ? std::max(1, hw / 2) : 1; // physical cores (4 on i7-6700K)
        }
        active_workers_ = n_threads;
        workers_.reserve((size_t)n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers_.emplace_back(&Mxfp4CpuPool::worker_loop, this, i);
        }
    }

    ~Mxfp4CpuPool() {
        wait();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int num_threads() const { return active_workers_; }

    // Asynchronous submit: groups identical expert blobs for prefill reuse, returns immediately.
    void submit_async(const Job* jobs, int n_jobs, int LD, int FE, float clamp_scale, bool split_half) {
        wait();
        if (n_jobs <= 0) return;
        n_jobs_ = n_jobs;
        LD_ = LD;
        FE_ = FE;
        clamp_scale_ = clamp_scale;
        split_half_ = split_half;

        sorted_jobs_.assign(jobs, jobs + n_jobs);
        if (n_jobs > 1) {
            std::sort(sorted_jobs_.begin(), sorted_jobs_.end(),
                      [](const Job& a, const Job& b) { return a.blob < b.blob; });
        }
        groups_.clear();
        for (int i = 0; i < n_jobs; ) {
            int j = i + 1;
            while (j < n_jobs && sorted_jobs_[(size_t)j].blob == sorted_jobs_[(size_t)i].blob) ++j;
            groups_.push_back({sorted_jobs_[(size_t)i].blob, i, j - i});
            i = j;
        }
        n_groups_ = (int)groups_.size();
        tiles_per_w1_ = (FE + kTileW1 - 1) / kTileW1;
        tiles_per_w2_ = (LD + kTileW2 - 1) / kTileW2;
        total_w1_tasks_ = n_groups_ * tiles_per_w1_;
        total_w2_tasks_ = n_groups_ * tiles_per_w2_;
        h_all_.ensure((size_t)n_jobs * (size_t)FE);
        lat_q8_.ensure(n_jobs, LD);
        h_q8_.ensure(n_jobs, FE);
        // Quantize each job's tiny latent[LD] once (~1 us) on submit
        for (int j = 0; j < n_jobs; ++j) {
            quantize_f32_to_q8(sorted_jobs_[(size_t)j].latent,
                               lat_q8_.scales(j), lat_q8_.qs(j), LD);
        }

        next_w1_.store(0, std::memory_order_relaxed);
        w1_done_.store(0, std::memory_order_relaxed);
        next_hq_.store(0, std::memory_order_relaxed);
        hq_done_.store(0, std::memory_order_relaxed);
        next_w2_.store(0, std::memory_order_relaxed);
        completed_workers_.store(0, std::memory_order_relaxed);
        busy_ = true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
    }

    void wait() {
        if (!busy_) return;
        for (int sp = 0; sp < 800; ++sp) {
            if (completed_workers_.load(std::memory_order_acquire) == active_workers_) {
                busy_ = false;
                return;
            }
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() {
            return completed_workers_.load(std::memory_order_acquire) == active_workers_;
        });
        busy_ = false;
    }
};

} // namespace strata::mistral5

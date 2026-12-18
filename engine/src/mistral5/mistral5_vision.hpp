#pragma once

#include "strata/mistral5/engine.hpp"
#include "mistral5_kernels.cuh"
#include "mistral5_safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#include "../../third_party/stb/stb_image.h"

namespace strata::mistral5 {

struct PixtralLayerWeights {
    float* attn_norm = nullptr; // [2048]
    __half* wq = nullptr;       // [2048, 2048]
    __half* wk = nullptr;       // [2048, 2048]
    __half* wv = nullptr;       // [2048, 2048]
    __half* wo = nullptr;       // [2048, 2048]
    float* ffn_norm = nullptr;  // [2048]
    __half* w1 = nullptr;       // [6144, 2048]
    __half* w2 = nullptr;       // [2048, 6144]
    __half* w3 = nullptr;       // [6144, 2048]
};

struct PixtralVisionWeights {
    bool loaded = false;
    __half* patch_conv = nullptr;   // [2048, 3*14*14 = 588]
    float* ln_pre = nullptr;        // [2048]
    std::vector<PixtralLayerWeights> layers; // [30]
    float* pre_proj_norm = nullptr; // [2048]
    __half* patch_merge = nullptr;  // [2048, 8192]
    __half* adapter_in = nullptr;   // [3072, 2048]
    __half* adapter_out = nullptr;  // [3072, 3072]
};

// Host-side Pixtral patches in the final patch layout [gh * gw, 3 * patch * patch].
// `data` is uninitialized storage when allocated; output is returned in either FP32 or raw FP16 bits.
struct PixtralPatchesF32 {
    std::unique_ptr<float[]> data;
    size_t count = 0;
    int gh = 0;
    int gw = 0;
};

struct PixtralPatchesF16 {
    std::unique_ptr<uint16_t[]> data;
    size_t count = 0;
    int gh = 0;
    int gw = 0;
};

namespace detail {

// Exact host equivalent of kernels::clamp_f16_range + __float2half_rn for the finite normalized
// pixel values produced by Pixtral preprocessing (round-to-nearest-even, subnormals included).
inline uint16_t f32_to_f16_rn_clamped_bits(float v) {
    if (v != v) return 0x7e00u; // canonical quiet NaN (preprocessing never produces NaN)
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) {
        return (uint16_t)(sign | (mant ? 0x7e00u : 0x7c00u));
    }
    if (exp == 0u) return sign; // zero / float subnormal rounds to half zero
    if (exp > 142u) return (uint16_t)(sign | 0x7c00u); // overflow to Inf (unreachable after clamp)
    if (exp < 102u) return sign; // underflow below half min-subnormal/2
    if (exp < 113u) {
        // Half subnormal: 24-bit significand scaled by 2^24.
        const uint32_t sig = 0x800000u | mant;
        const uint32_t shift = 126u - exp; // 14..24
        const uint32_t half_mant = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        uint32_t m = half_mant;
        if (rem > halfway || (rem == halfway && (m & 1u))) ++m;
        return (uint16_t)(sign | m);
    }
    uint32_t half_exp = exp - 112u;
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x400u) {
            half_mant = 0;
            ++half_exp;
        }
    }
    if (half_exp >= 31u) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | (half_exp << 10) | half_mant);
}

struct StbiImageFree {
    void operator()(unsigned char* p) const { stbi_image_free(p); }
};
using StbiImage = std::unique_ptr<unsigned char, StbiImageFree>;

// Shared Pixtral preprocessing once the source image is decoded to RGBA.
template <typename OutT, typename ConvertFn>
inline bool pixtral_preprocess_rgba_impl(unsigned char* img, int orig_w, int orig_h, int comp,
                                         const std::string& label,
                                         const Mistral5Config& cfg,
                                         std::unique_ptr<OutT[]>& out_data,
                                         size_t& out_count,
                                         int& out_gh,
                                         int& out_gw,
                                         int num_threads,
                                         ConvertFn convert,
                                         std::string& err) {
    // stb fills alpha=255 for sources without an alpha channel; the blend below is the integer identity
    // for a==255, so only touch pixels when the source had an alpha channel and the pixel is translucent.
    if (comp == 2 || comp == 4) {
        for (size_t i = 0; i < (size_t)orig_w * (size_t)orig_h; ++i) {
            unsigned char* px = img + i * 4u;
            const unsigned int a = px[3];
            if (a == 255u) continue;
            for (int c = 0; c < 3; ++c) {
                px[c] = (unsigned char)((px[c] * a + 255u * (255u - a) + 127u) / 255u);
            }
        }
    }

    const int P = cfg.vis_patch;                  // 14
    const int M = cfg.vis_spatial_merge;          // 2
    const int mult = P * M;                       // 28
    const int max_sz = (cfg.vis_max_image_size / mult) * mult; // 1540
    if (max_sz < mult) {
        err = "invalid vision max_image_size";
        return false;
    }

    double scale = 1.0;
    if (orig_w > max_sz || orig_h > max_sz) {
        scale = std::min((double)max_sz / (double)orig_w, (double)max_sz / (double)orig_h);
    }
    auto calc_dim = [&](int orig) {
        int tokens = (int)std::ceil(((double)orig * scale) / (double)mult);
        tokens = std::max(1, std::min(tokens, max_sz / mult));
        return tokens * mult;
    };
    int new_w = calc_dim(orig_w);
    int new_h = calc_dim(orig_h);

    // Bilinear resize + CLIP normalize, written directly into the CHW patch layout:
    // patch [py, px] holds [c][dy][dx] with c outer, then dy, then dx.
    static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr float kStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

    const int gh = new_h / P;
    const int gw = new_w / P;
    const int patch_dim = 3 * P * P;
    const size_t patch_count = (size_t)gh * (size_t)gw * (size_t)patch_dim;
    try {
        out_data.reset(new (std::nothrow) OutT[patch_count]);
        if (!out_data) {
            err = "out of memory while preparing image patches for '" + label + "'";
            return false;
        }
        std::vector<int> x0_arr((size_t)new_w);
        std::vector<int> x1_arr((size_t)new_w);
        std::vector<float> wx_arr((size_t)new_w);
        const float sx = (float)orig_w / (float)new_w;
        const float sy = (float)orig_h / (float)new_h;
        for (int x = 0; x < new_w; ++x) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int x0 = std::max(0, std::min(orig_w - 1, (int)std::floor(fx)));
            int x1 = std::min(orig_w - 1, x0 + 1);
            float wx = std::max(0.0f, std::min(1.0f, fx - x0));
            x0_arr[(size_t)x] = x0;
            x1_arr[(size_t)x] = x1;
            wx_arr[(size_t)x] = wx;
        }
        OutT* dst_base = out_data.get();
        auto process_row = [&](int y) {
            float fy = (y + 0.5f) * sy - 0.5f;
            int y0 = std::max(0, std::min(orig_h - 1, (int)std::floor(fy)));
            int y1 = std::min(orig_h - 1, y0 + 1);
            float wy = std::max(0.0f, std::min(1.0f, fy - y0));
            const int py = y / P;
            const int dy = y - py * P;
            const unsigned char* row0 = img + ((size_t)y0 * orig_w) * 4u;
            const unsigned char* row1 = img + ((size_t)y1 * orig_w) * 4u;
            int px = 0, dx = 0;
            for (int x = 0; x < new_w; ++x) {
                const unsigned char* p00 = row0 + (size_t)x0_arr[(size_t)x] * 4u;
                const unsigned char* p01 = row0 + (size_t)x1_arr[(size_t)x] * 4u;
                const unsigned char* p10 = row1 + (size_t)x0_arr[(size_t)x] * 4u;
                const unsigned char* p11 = row1 + (size_t)x1_arr[(size_t)x] * 4u;
                const float wx = wx_arr[(size_t)x];
                const size_t patch_off = ((size_t)py * (size_t)gw + (size_t)px) * (size_t)patch_dim;
                const size_t inner = (size_t)dy * (size_t)P + (size_t)dx;
                for (int c = 0; c < 3; ++c) {
                    float v0 = p00[c] * (1.0f - wx) + p01[c] * wx;
                    float v1 = p10[c] * (1.0f - wx) + p11[c] * wx;
                    float v = (v0 * (1.0f - wy) + v1 * wy) * (1.0f / 255.0f);
                    const float norm = (v - kMean[c]) / kStd[c];
                    dst_base[patch_off + (size_t)c * (size_t)(P * P) + inner] = convert(norm);
                }
                if (++dx == P) {
                    dx = 0;
                    ++px;
                }
            }
        };

        int hw = (num_threads > 0) ? num_threads : (int)std::thread::hardware_concurrency();
        if (hw < 1) hw = 1;
        if (hw > 8) hw = 8;
        if (hw > new_h) hw = new_h;
        if ((size_t)new_h * (size_t)new_w < 16384u) hw = 1;
        if (hw <= 1) {
            for (int y = 0; y < new_h; ++y) process_row(y);
        } else {
            std::atomic<int> next_row{0};
            auto worker = [&]() {
                for (;;) {
                    int y = next_row.fetch_add(1, std::memory_order_relaxed);
                    if (y >= new_h) break;
                    process_row(y);
                }
            };
            std::vector<std::thread> threads;
            threads.reserve((size_t)(hw - 1));
            try {
                for (int t = 1; t < hw; ++t) threads.emplace_back(worker);
            } catch (const std::system_error&) {
                // Fall back to however many workers started plus this thread.
            }
            worker();
            for (auto& th : threads) th.join();
        }
    } catch (const std::bad_alloc&) {
        err = "out of memory while preparing image '" + label + "'";
        return false;
    }

    out_count = patch_count;
    out_gh = gh;
    out_gw = gw;
    return true;
}

template <typename OutT, typename ConvertFn>
inline bool pixtral_preprocess_file_impl(const std::string& path,
                                         const Mistral5Config& cfg,
                                         std::unique_ptr<OutT[]>& out_data,
                                         size_t& out_count,
                                         int& out_gh,
                                         int& out_gw,
                                         int num_threads,
                                         ConvertFn convert,
                                         std::string& err) {
    constexpr unsigned long long kMaxImagePixels = 32ull * 1024ull * 1024ull;
    int info_w = 0, info_h = 0, info_comp = 0;
    if (!stbi_info(path.c_str(), &info_w, &info_h, &info_comp) || info_w <= 0 || info_h <= 0) {
        err = "failed to read image header '" + path + "': " + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    if ((unsigned long long)info_w * (unsigned long long)info_h > kMaxImagePixels) {
        err = "image too large '" + path + "' (" + std::to_string(info_w) + "x" + std::to_string(info_h) +
              ", max " + std::to_string(kMaxImagePixels) + " pixels)";
        return false;
    }

    int orig_w = 0, orig_h = 0, comp = 0;
    // Load as RGBA so images with alpha can be composited over white like the reference.
    StbiImage img_guard(stbi_load(path.c_str(), &orig_w, &orig_h, &comp, 4));
    if (!img_guard || orig_w <= 0 || orig_h <= 0) {
        err = "failed to load image '" + path + "': " + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    if ((unsigned long long)orig_w * (unsigned long long)orig_h > kMaxImagePixels) {
        err = "image too large '" + path + "' (" + std::to_string(orig_w) + "x" + std::to_string(orig_h) +
              ", max " + std::to_string(kMaxImagePixels) + " pixels)";
        return false;
    }
    return pixtral_preprocess_rgba_impl<OutT>(img_guard.get(), orig_w, orig_h, comp, path, cfg,
                                              out_data, out_count, out_gh, out_gw,
                                              num_threads, convert, err);
}

template <typename OutT, typename ConvertFn>
inline bool pixtral_preprocess_memory_impl(const unsigned char* data, size_t size,
                                           const Mistral5Config& cfg,
                                           std::unique_ptr<OutT[]>& out_data,
                                           size_t& out_count,
                                           int& out_gh,
                                           int& out_gw,
                                           int num_threads,
                                           ConvertFn convert,
                                           std::string& err) {
    constexpr unsigned long long kMaxImagePixels = 32ull * 1024ull * 1024ull;
    if (!data || size == 0) {
        err = "empty image data";
        return false;
    }
    if (size > 0x7fffffffULL) {
        err = "image data too large";
        return false;
    }
    const int slen = (int)size;
    int info_w = 0, info_h = 0, info_comp = 0;
    if (!stbi_info_from_memory(data, slen, &info_w, &info_h, &info_comp) || info_w <= 0 || info_h <= 0) {
        err = std::string("failed to read image header: ") +
              (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    if ((unsigned long long)info_w * (unsigned long long)info_h > kMaxImagePixels) {
        err = "image too large 'in-memory image' (" + std::to_string(info_w) + "x" +
              std::to_string(info_h) + ", max " + std::to_string(kMaxImagePixels) + " pixels)";
        return false;
    }

    int orig_w = 0, orig_h = 0, comp = 0;
    // Load as RGBA so images with alpha can be composited over white like the reference.
    StbiImage img_guard(stbi_load_from_memory(data, slen, &orig_w, &orig_h, &comp, 4));
    if (!img_guard || orig_w <= 0 || orig_h <= 0) {
        err = std::string("failed to load image: ") +
              (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    if ((unsigned long long)orig_w * (unsigned long long)orig_h > kMaxImagePixels) {
        err = "image too large 'in-memory image' (" + std::to_string(orig_w) + "x" +
              std::to_string(orig_h) + ", max " + std::to_string(kMaxImagePixels) + " pixels)";
        return false;
    }
    return pixtral_preprocess_rgba_impl<OutT>(img_guard.get(), orig_w, orig_h, comp, "in-memory image",
                                              cfg, out_data, out_count, out_gh, out_gw,
                                              num_threads, convert, err);
}

} // namespace detail

// Preprocess an RGB image file into Pixtral patches (uninitialized output buffer, no zero-fill):
// - Resizes preserving aspect ratio so max(H, W) <= max_image_size (1540) and H, W are multiples of patch*merge (28).
// - Normalizes with CLIP mean/std.
// - Outputs patches [gh * gw, 3 * patch * patch] in CHW patch order.
inline bool pixtral_preprocess_image_f32(const std::string& path,
                                         const Mistral5Config& cfg,
                                         PixtralPatchesF32& out,
                                         std::string& err,
                                         int num_threads = 0) {
    out = PixtralPatchesF32{};
    auto conv = [](float v) { return v; };
    return detail::pixtral_preprocess_file_impl<float>(path, cfg, out.data, out.count, out.gh, out.gw,
                                                       num_threads, conv, err);
}

// Preprocess directly into host FP16 patch bits matching device clamp_f16_range + __float2half_rn.
inline bool pixtral_preprocess_image_f16(const std::string& path,
                                         const Mistral5Config& cfg,
                                         PixtralPatchesF16& out,
                                         std::string& err,
                                         int num_threads = 0) {
    out = PixtralPatchesF16{};
    auto conv = [](float v) { return detail::f32_to_f16_rn_clamped_bits(v); };
    return detail::pixtral_preprocess_file_impl<uint16_t>(path, cfg, out.data, out.count, out.gh, out.gw,
                                                          num_threads, conv, err);
}

// Same preprocessing as pixtral_preprocess_image_f32(), decoding directly from an
// in-memory encoded image (PNG/JPG/BMP/PPM bytes) with stbi_load_from_memory.
inline bool pixtral_preprocess_image_memory_f32(const unsigned char* data, size_t size,
                                                const Mistral5Config& cfg,
                                                PixtralPatchesF32& out,
                                                std::string& err,
                                                int num_threads = 0) {
    out = PixtralPatchesF32{};
    auto conv = [](float v) { return v; };
    return detail::pixtral_preprocess_memory_impl<float>(data, size, cfg, out.data, out.count, out.gh, out.gw,
                                                         num_threads, conv, err);
}

// Same preprocessing as pixtral_preprocess_image_f16(), decoding directly from an
// in-memory encoded image (PNG/JPG/BMP/PPM bytes) with stbi_load_from_memory.
inline bool pixtral_preprocess_image_memory_f16(const unsigned char* data, size_t size,
                                                const Mistral5Config& cfg,
                                                PixtralPatchesF16& out,
                                                std::string& err,
                                                int num_threads = 0) {
    out = PixtralPatchesF16{};
    auto conv = [](float v) { return detail::f32_to_f16_rn_clamped_bits(v); };
    return detail::pixtral_preprocess_memory_impl<uint16_t>(data, size, cfg, out.data, out.count, out.gh, out.gw,
                                                            num_threads, conv, err);
}

// Compatibility wrapper returning a zero-initialized std::vector<float>.
inline bool pixtral_preprocess_image(const std::string& path,
                                     const Mistral5Config& cfg,
                                     std::vector<float>& patches_out,
                                     int& gh_out, int& gw_out,
                                     std::string& err) {
    PixtralPatchesF32 tmp;
    if (!pixtral_preprocess_image_f32(path, cfg, tmp, err)) return false;
    try {
        patches_out.assign(tmp.data.get(), tmp.data.get() + tmp.count);
    } catch (const std::bad_alloc&) {
        err = "out of memory while preparing image '" + path + "'";
        return false;
    }
    gh_out = tmp.gh;
    gw_out = tmp.gw;
    return true;
}

// Compatibility wrapper for in-memory image bytes returning std::vector<float>.
inline bool pixtral_preprocess_image_memory(const unsigned char* data, size_t size,
                                            const Mistral5Config& cfg,
                                            std::vector<float>& patches_out,
                                            int& gh_out, int& gw_out,
                                            std::string& err) {
    PixtralPatchesF32 tmp;
    if (!pixtral_preprocess_image_memory_f32(data, size, cfg, tmp, err)) return false;
    try {
        patches_out.assign(tmp.data.get(), tmp.data.get() + tmp.count);
    } catch (const std::bad_alloc&) {
        err = "out of memory while preparing image 'in-memory image'";
        return false;
    }
    gh_out = tmp.gh;
    gw_out = tmp.gw;
    return true;
}

} // namespace strata::mistral5

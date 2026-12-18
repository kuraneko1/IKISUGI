#pragma once

#include "strata/mistral5/engine.hpp"
#include "mistral5_kernels.cuh"
#include "mistral5_safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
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

struct StbiImageFree { void operator()(unsigned char* p) const { stbi_image_free(p); } };
using StbiImage = std::unique_ptr<unsigned char, StbiImageFree>;

// Shared Pixtral preprocessing once the source image is decoded to RGBA.
inline bool pixtral_preprocess_rgba(StbiImage& img_guard,
                                    int orig_w, int orig_h,
                                    const std::string& label,
                                    const Mistral5Config& cfg,
                                    std::vector<float>& patches_out,
                                    int& gh_out, int& gw_out,
                                    std::string& err) {
    constexpr unsigned long long kMaxImagePixels = 32ull * 1024ull * 1024ull;
    if ((unsigned long long)orig_w * (unsigned long long)orig_h > kMaxImagePixels) {
        err = "image too large '" + label + "' (" + std::to_string(orig_w) + "x" + std::to_string(orig_h) +
              ", max " + std::to_string(kMaxImagePixels) + " pixels)";
        return false;
    }
    unsigned char* img = img_guard.get();
    // Composite alpha over white like the reference.
    for (size_t i = 0; i < (size_t)orig_w * (size_t)orig_h; ++i) {
        unsigned char* px = img + i * 4u;
        const unsigned int a = px[3];
        for (int c = 0; c < 3; ++c) {
            px[c] = (unsigned char)((px[c] * a + 255u * (255u - a) + 127u) / 255u);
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

    // Bilinear resize + CLIP normalize -> CHW float [3, new_h, new_w]
    static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr float kStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

    std::vector<float> chw;
    try {
        chw.resize((size_t)3 * (size_t)new_h * (size_t)new_w);
    } catch (const std::bad_alloc&) {
        err = "out of memory while preparing image '" + label + "'";
        return false;
    }
    const float sx = (float)orig_w / (float)new_w;
    const float sy = (float)orig_h / (float)new_h;

    for (int y = 0; y < new_h; ++y) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int y0 = std::max(0, std::min(orig_h - 1, (int)std::floor(fy)));
        int y1 = std::min(orig_h - 1, y0 + 1);
        float wy = std::max(0.0f, std::min(1.0f, fy - y0));
        for (int x = 0; x < new_w; ++x) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int x0 = std::max(0, std::min(orig_w - 1, (int)std::floor(fx)));
            int x1 = std::min(orig_w - 1, x0 + 1);
            float wx = std::max(0.0f, std::min(1.0f, fx - x0));

            const unsigned char* p00 = img + ((size_t)y0 * orig_w + x0) * 4;
            const unsigned char* p01 = img + ((size_t)y0 * orig_w + x1) * 4;
            const unsigned char* p10 = img + ((size_t)y1 * orig_w + x0) * 4;
            const unsigned char* p11 = img + ((size_t)y1 * orig_w + x1) * 4;
            for (int c = 0; c < 3; ++c) {
                float v0 = p00[c] * (1.0f - wx) + p01[c] * wx;
                float v1 = p10[c] * (1.0f - wx) + p11[c] * wx;
                float v = (v0 * (1.0f - wy) + v1 * wy) * (1.0f / 255.0f);
                chw[((size_t)c * new_h + y) * new_w + x] = (v - kMean[c]) / kStd[c];
            }
        }
    }

    img_guard.reset(); // release the RGBA source before allocating patch output
    const int gh = new_h / P;
    const int gw = new_w / P;
    const int patch_dim = 3 * P * P;
    try {
        patches_out.resize((size_t)gh * (size_t)gw * (size_t)patch_dim);
    } catch (const std::bad_alloc&) {
        err = "out of memory while preparing image patches for '" + label + "'";
        return false;
    }

    for (int py = 0; py < gh; ++py) {
        for (int px = 0; px < gw; ++px) {
            float* dst = patches_out.data() + ((size_t)py * gw + px) * patch_dim;
            int idx = 0;
            for (int c = 0; c < 3; ++c) {
                const float* ch = chw.data() + (size_t)c * new_h * new_w;
                for (int dy = 0; dy < P; ++dy) {
                    const float* row = ch + (size_t)(py * P + dy) * new_w + px * P;
                    for (int dx = 0; dx < P; ++dx) {
                        dst[idx++] = row[dx];
                    }
                }
            }
        }
    }
    gh_out = gh;
    gw_out = gw;
    return true;
}

// Preprocess an RGB image file (PNG/JPG/BMP/PPM) into Pixtral patches:
// - Resizes preserving aspect ratio so max(H, W) <= max_image_size (1540) and H, W are multiples of patch*merge (28).
// - Normalizes with CLIP mean/std.
// - Outputs patches [gh * gw, 3 * patch * patch] in CHW patch order.
inline bool pixtral_preprocess_image(const std::string& path,
                                     const Mistral5Config& cfg,
                                     std::vector<float>& patches_out,
                                     int& gh_out, int& gw_out,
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
    return pixtral_preprocess_rgba(img_guard, orig_w, orig_h, path, cfg, patches_out, gh_out, gw_out, err);
}

// Same preprocessing as pixtral_preprocess_image(), decoding directly from an
// in-memory encoded image (PNG/JPG/BMP/PPM bytes) with stbi_load_from_memory.
inline bool pixtral_preprocess_image_memory(const unsigned char* data, size_t size,
                                            const Mistral5Config& cfg,
                                            std::vector<float>& patches_out,
                                            int& gh_out, int& gw_out,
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
        err = "image too large '" + std::string("in-memory image") + "' (" + std::to_string(info_w) + "x" +
              std::to_string(info_h) + ", max " + std::to_string(kMaxImagePixels) + " pixels)";
        return false;
    }

    int orig_w = 0, orig_h = 0, comp = 0;
    StbiImage img_guard(stbi_load_from_memory(data, slen, &orig_w, &orig_h, &comp, 4));
    if (!img_guard || orig_w <= 0 || orig_h <= 0) {
        err = std::string("failed to load image: ") +
              (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    return pixtral_preprocess_rgba(img_guard, orig_w, orig_h, "in-memory image", cfg, patches_out, gh_out, gw_out, err);
}

} // namespace strata::mistral5

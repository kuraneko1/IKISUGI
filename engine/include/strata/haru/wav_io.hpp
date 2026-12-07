// include/strata/haru/wav_io.hpp - Zero-dependency 24 kHz mono/stereo WAV reader & writer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::haru {

inline bool read_wav_mono_f32(const std::string& path, int target_sr, std::vector<float>& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open WAV: " + path;
        return false;
    }
    char riff[4];
    uint32_t riff_sz = 0;
    char wave[4];
    ifs.read(riff, 4);
    ifs.read(reinterpret_cast<char*>(&riff_sz), 4);
    ifs.read(wave, 4);
    if (!ifs || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(wave, "WAVE", 4) != 0) {
        err = "not a RIFF/WAVE file: " + path;
        return false;
    }
    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sample_rate = 0;
    std::vector<uint8_t> pcm;
    while (ifs) {
        char cid[4];
        uint32_t csz = 0;
        ifs.read(cid, 4);
        ifs.read(reinterpret_cast<char*>(&csz), 4);
        if (!ifs) break;
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            uint32_t byte_rate = 0;
            uint16_t block_align = 0;
            ifs.read(reinterpret_cast<char*>(&audio_fmt), 2);
            ifs.read(reinterpret_cast<char*>(&channels), 2);
            ifs.read(reinterpret_cast<char*>(&sample_rate), 4);
            ifs.read(reinterpret_cast<char*>(&byte_rate), 4);
            ifs.read(reinterpret_cast<char*>(&block_align), 2);
            ifs.read(reinterpret_cast<char*>(&bits), 2);
            if (csz > 16) ifs.seekg(static_cast<std::streamoff>(csz - 16), std::ios::cur);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            pcm.resize(csz);
            ifs.read(reinterpret_cast<char*>(pcm.data()), static_cast<std::streamsize>(csz));
            break;
        } else {
            ifs.seekg(static_cast<std::streamoff>(csz + (csz & 1u)), std::ios::cur);
        }
    }
    if (pcm.empty() || channels == 0 || sample_rate == 0) {
        err = "invalid or empty WAV data: " + path;
        return false;
    }
    std::vector<float> mono;
    if (audio_fmt == 1 && bits == 16) {
        const size_t n_frames = pcm.size() / (2u * channels);
        mono.resize(n_frames);
        const auto* s = reinterpret_cast<const int16_t*>(pcm.data());
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < channels; ++c) acc += static_cast<float>(s[i * channels + c]) / 32768.0f;
            mono[i] = acc / static_cast<float>(channels);
        }
    } else if (audio_fmt == 3 && bits == 32) {
        const size_t n_frames = pcm.size() / (4u * channels);
        mono.resize(n_frames);
        const auto* s = reinterpret_cast<const float*>(pcm.data());
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < channels; ++c) acc += s[i * channels + c];
            mono[i] = acc / static_cast<float>(channels);
        }
    } else {
        err = "unsupported WAV format (need 16-bit PCM or 32-bit float): " + path;
        return false;
    }

    if (static_cast<int>(sample_rate) == target_sr || target_sr <= 0) {
        out = std::move(mono);
        return true;
    }
    const double ratio = static_cast<double>(target_sr) / static_cast<double>(sample_rate);
    const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(mono.size()) * ratio));
    out.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        const double src_pos = static_cast<double>(i) / ratio;
        const size_t i0 = std::min(mono.size() - 1, static_cast<size_t>(src_pos));
        const size_t i1 = std::min(mono.size() - 1, i0 + 1);
        const float frac = static_cast<float>(src_pos - static_cast<double>(i0));
        out[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
    }
    return true;
}

inline bool write_wav_pcm16(const std::string& path, const float* samples, size_t n_samples, int sample_rate,
                            std::string& err) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        err = "cannot create WAV: " + path;
        return false;
    }
    const uint32_t data_bytes = static_cast<uint32_t>(n_samples * 2);
    const uint32_t riff_sz = 36 + data_bytes;
    const uint32_t fmt_sz = 16;
    const uint16_t audio_fmt = 1, channels = 1, bits = 16, block_align = 2;
    const uint32_t sr = static_cast<uint32_t>(sample_rate);
    const uint32_t byte_rate = sr * block_align;
    ofs.write("RIFF", 4);
    ofs.write(reinterpret_cast<const char*>(&riff_sz), 4);
    ofs.write("WAVE", 4);
    ofs.write("fmt ", 4);
    ofs.write(reinterpret_cast<const char*>(&fmt_sz), 4);
    ofs.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    ofs.write(reinterpret_cast<const char*>(&channels), 2);
    ofs.write(reinterpret_cast<const char*>(&sr), 4);
    ofs.write(reinterpret_cast<const char*>(&byte_rate), 4);
    ofs.write(reinterpret_cast<const char*>(&block_align), 2);
    ofs.write(reinterpret_cast<const char*>(&bits), 2);
    ofs.write("data", 4);
    ofs.write(reinterpret_cast<const char*>(&data_bytes), 4);
    std::vector<int16_t> pcm(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        float x = std::max(-1.0f, std::min(1.0f, samples[i]));
        pcm[i] = static_cast<int16_t>(std::lrintf(x * 32767.0f));
    }
    ofs.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
    return static_cast<bool>(ofs);
}

}  // namespace strata::haru

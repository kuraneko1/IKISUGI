// include/strata/haru/safetensors.hpp - Zero-dependency C++20 mmap safetensors loader.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::haru {

enum class StDtype : uint8_t {
    Unknown = 0,
    F32,
    F16,
    BF16,
    I8,
    I32,
    I64,
};

struct StTensorInfo {
    std::string name;
    StDtype dtype = StDtype::Unknown;
    std::vector<int64_t> shape;
    size_t data_begin = 0;  // byte offset relative to tensor data section
    size_t data_end = 0;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }
    size_t nbytes() const { return data_end - data_begin; }
};

/// Read-only memory-mapped safetensors archive.
class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile();

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;
    SafeTensorsFile(SafeTensorsFile&& other) noexcept;
    SafeTensorsFile& operator=(SafeTensorsFile&& other) noexcept;

    bool open(const std::string& path, std::string& err);
    void close();

    bool is_open() const { return base_ != nullptr; }
    const std::string& path() const { return path_; }

    const StTensorInfo* find(const std::string& name) const;
    const void* data_ptr(const StTensorInfo& info) const;
    const std::unordered_map<std::string, StTensorInfo>& tensors() const { return tensors_; }

    /// Convert any F32/F16/BF16 tensor to host float32 vector.
    bool read_f32(const std::string& name, std::vector<float>& out, std::string& err) const;
    /// Convert any F32/F16/BF16 tensor to host IEEE-754 float16 (uint16_t bits).
    bool read_f16(const std::string& name, std::vector<uint16_t>& out, std::string& err) const;
    /// Convert any F32/F16/BF16 tensor to host bfloat16 (uint16_t bits).
    bool read_bf16(const std::string& name, std::vector<uint16_t>& out, std::string& err) const;

private:
    std::string path_;
    void* base_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, StTensorInfo> tensors_;
};

/// Minimal scalar conversion helpers (portable C++20, no CUDA header dependency).
float bf16_to_f32(uint16_t bits);
float f16_to_f32(uint16_t bits);
uint16_t f32_to_f16(float x);
uint16_t f32_to_bf16(float x);

}  // namespace strata::haru

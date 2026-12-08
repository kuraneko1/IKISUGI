// src/haru/safetensors.cpp - Zero-dependency C++20 mmap safetensors loader.
#include "strata/haru/safetensors.hpp"

#include "json_min.hpp"

#include <cmath>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::haru {

float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
    if (abs_u >= 0x477FE000u) return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite fp16
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t shift = 125u - (abs_u >> 23);
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rounded = mant + half_bit - 1u + ((mant >> shift) & 1u);
        return static_cast<uint16_t>(sign | (rounded >> shift));
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
    return static_cast<uint16_t>(sign | (exp + (rounded >> 13)));
}

namespace {
StDtype parse_dtype(const std::string& s) {
    if (s == "F32") return StDtype::F32;
    if (s == "F16") return StDtype::F16;
    if (s == "BF16") return StDtype::BF16;
    if (s == "I8") return StDtype::I8;
    if (s == "I32") return StDtype::I32;
    if (s == "I64") return StDtype::I64;
    return StDtype::Unknown;
}
}  // namespace

SafeTensorsFile::~SafeTensorsFile() { close(); }

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile&& other) noexcept
    : path_(std::move(other.path_)),
      base_(other.base_),
      file_size_(other.file_size_),
      data_offset_(other.data_offset_),
      tensors_(std::move(other.tensors_)) {
    other.base_ = nullptr;
    other.file_size_ = 0;
    other.data_offset_ = 0;
}

SafeTensorsFile& SafeTensorsFile::operator=(SafeTensorsFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        base_ = other.base_;
        file_size_ = other.file_size_;
        data_offset_ = other.data_offset_;
        tensors_ = std::move(other.tensors_);
        other.base_ = nullptr;
        other.file_size_ = 0;
        other.data_offset_ = 0;
    }
    return *this;
}

void SafeTensorsFile::close() {
    if (base_) {
#if defined(_WIN32)
        UnmapViewOfFile(base_);
#else
        munmap(base_, file_size_);
#endif
        base_ = nullptr;
    }
    file_size_ = 0;
    data_offset_ = 0;
    tensors_.clear();
}

bool SafeTensorsFile::open(const std::string& path, std::string& err) {
    close();
    path_ = path;
#if defined(_WIN32)
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        err = "cannot open safetensors: " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart < 8) {
        CloseHandle(fh);
        err = "invalid safetensors size: " + path;
        return false;
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(fh);
    if (!mh) {
        err = "CreateFileMapping failed: " + path;
        return false;
    }
    base_ = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mh);
    if (!base_) {
        err = "MapViewOfFile failed: " + path;
        return false;
    }
    file_size_ = static_cast<size_t>(sz.QuadPart);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open safetensors: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        err = "invalid safetensors size: " + path;
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        err = "mmap failed: " + path;
        return false;
    }
    base_ = p;
#endif
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base_, sizeof(hdr_len));
    if (hdr_len > file_size_ - 8) {
        close();
        err = "corrupt safetensors header length";
        return false;
    }
    data_offset_ = 8 + static_cast<size_t>(hdr_len);
    std::string_view hdr_view(static_cast<const char*>(base_) + 8, static_cast<size_t>(hdr_len));

    detail::JsonVal root;
    detail::JsonParser parser(hdr_view);
    if (!parser.parse(root, err) || root.type != detail::JsonVal::Object) {
        close();
        if (err.empty()) err = "safetensors header is not a JSON object";
        return false;
    }

    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") continue;
        if (val.type != detail::JsonVal::Object) continue;
        StTensorInfo info;
        info.name = name;
        if (auto* dt = val.get("dtype")) info.dtype = parse_dtype(dt->as_str());
        if (auto* sh = val.get("shape"); sh && sh->type == detail::JsonVal::Array) {
            for (const auto& d : sh->arr) info.shape.push_back(d.as_i64());
        }
        if (auto* off = val.get("data_offsets"); off && off->type == detail::JsonVal::Array && off->arr.size() == 2) {
            const int64_t b_i64 = off->arr[0].as_i64();
            const int64_t e_i64 = off->arr[1].as_i64();
            if (b_i64 < 0 || e_i64 < b_i64) {
                close();
                err = "negative or inverted tensor offset for " + name;
                return false;
            }
            info.data_begin = static_cast<size_t>(b_i64);
            info.data_end = static_cast<size_t>(e_i64);
        }
        if (info.data_end > file_size_ - data_offset_ || info.data_end < info.data_begin) {
            close();
            err = "out-of-range tensor offset for " + name;
            return false;
        }
        const size_t elem_sz = (info.dtype == StDtype::F32 || info.dtype == StDtype::I32) ? 4u :
                               (info.dtype == StDtype::F16 || info.dtype == StDtype::BF16) ? 2u :
                               (info.dtype == StDtype::I64) ? 8u :
                               (info.dtype == StDtype::I8) ? 1u : 0u;
        if (elem_sz > 0) {
            const size_t n_el = info.numel();
            if (n_el > (info.data_end - info.data_begin) / elem_sz) {
                close();
                err = "truncated tensor data for " + name;
                return false;
            }
        }
        tensors_.emplace(name, std::move(info));
    }
    return true;
}

const StTensorInfo* SafeTensorsFile::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const void* SafeTensorsFile::data_ptr(const StTensorInfo& info) const {
    return static_cast<const uint8_t*>(base_) + data_offset_ + info.data_begin;
}

bool SafeTensorsFile::read_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
    const StTensorInfo* info = find(name);
    if (!info) {
        err = "missing tensor: " + name;
        return false;
    }
    const size_t n = info->numel();
    out.resize(n);
    const void* src = data_ptr(*info);
    if (info->dtype == StDtype::F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
        return true;
    }
    if (info->dtype == StDtype::BF16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
        return true;
    }
    if (info->dtype == StDtype::F16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
        return true;
    }
    err = "unsupported dtype for read_f32: " + name;
    return false;
}

bool SafeTensorsFile::read_f16(const std::string& name, std::vector<uint16_t>& out, std::string& err) const {
    const StTensorInfo* info = find(name);
    if (!info) {
        err = "missing tensor: " + name;
        return false;
    }
    const size_t n = info->numel();
    out.resize(n);
    const void* src = data_ptr(*info);
    if (info->dtype == StDtype::F16) {
        std::memcpy(out.data(), src, n * sizeof(uint16_t));
        return true;
    }
    if (info->dtype == StDtype::BF16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16(bf16_to_f32(p[i]));
        return true;
    }
    if (info->dtype == StDtype::F32) {
        const auto* p = static_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16(p[i]);
        return true;
    }
    err = "unsupported dtype for read_f16: " + name;
    return false;
}

bool SafeTensorsFile::read_bf16(const std::string& name, std::vector<uint16_t>& out, std::string& err) const {
    const StTensorInfo* info = find(name);
    if (!info) {
        err = "missing tensor: " + name;
        return false;
    }
    const size_t n = info->numel();
    out.resize(n);
    const void* src = data_ptr(*info);
    if (info->dtype == StDtype::BF16) {
        std::memcpy(out.data(), src, n * sizeof(uint16_t));
        return true;
    }
    if (info->dtype == StDtype::F32) {
        const auto* p = static_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(p[i]);
        return true;
    }
    if (info->dtype == StDtype::F16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(f16_to_f32(p[i]));
        return true;
    }
    err = "unsupported dtype for read_bf16: " + name;
    return false;
}

}  // namespace strata::haru

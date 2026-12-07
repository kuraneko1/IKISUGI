#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::qwen35 {

/// Host-only memory allocator backed by anonymous mmap + MADV_HUGEPAGE on Linux
/// (falling back to aligned_alloc / malloc when mmap fails or on non-Linux).
/// Intended strictly for CPU-only buffers (e.g., host-only MoE weights with L.n_slots == 0)
/// that are never passed to cudaMemcpyAsync.
class HostHugeBuffer {
public:
    enum class Kind {
        None,
        MmapHuge,
        Mmap,
        Malloc,
    };

    HostHugeBuffer() = default;
    ~HostHugeBuffer() { reset(); }

    HostHugeBuffer(const HostHugeBuffer&) = delete;
    HostHugeBuffer& operator=(const HostHugeBuffer&) = delete;

    HostHugeBuffer(HostHugeBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0)),
          kind_(std::exchange(other.kind_, Kind::None)) {}

    HostHugeBuffer& operator=(HostHugeBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0);
            kind_ = std::exchange(other.kind_, Kind::None);
        }
        return *this;
    }

    bool allocate(size_t bytes) {
        reset();
        if (bytes == 0) return true;

#if defined(__linux__)
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            bool advised = false;
#if defined(MADV_HUGEPAGE)
            advised = (::madvise(p, bytes, MADV_HUGEPAGE) == 0);
#endif
            ptr_ = static_cast<uint8_t*>(p);
            bytes_ = bytes;
            kind_ = advised ? Kind::MmapHuge : Kind::Mmap;
            return true;
        }
#endif

        void* fallback = nullptr;
#if !defined(_WIN32)
        constexpr size_t kAlign = 64;
        if (bytes <= SIZE_MAX - (kAlign - 1)) {
            const size_t aligned_bytes = (bytes + (kAlign - 1)) & ~(kAlign - 1);
            fallback = std::aligned_alloc(kAlign, aligned_bytes);
        }
#endif
        if (!fallback) {
            fallback = std::malloc(bytes);
        }
        if (!fallback) return false;

        ptr_ = static_cast<uint8_t*>(fallback);
        bytes_ = bytes;
        kind_ = Kind::Malloc;
        return true;
    }

    void reset() noexcept {
        if (!ptr_) {
            bytes_ = 0;
            kind_ = Kind::None;
            return;
        }
#if defined(__linux__)
        if (kind_ == Kind::MmapHuge || kind_ == Kind::Mmap) {
            (void) ::munmap(ptr_, bytes_);
        } else {
            std::free(ptr_);
        }
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr;
        bytes_ = 0;
        kind_ = Kind::None;
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return bytes_; }
    Kind kind() const noexcept { return kind_; }
    bool is_huge_mmap() const noexcept { return kind_ == Kind::MmapHuge; }

    const char* kind_str() const noexcept {
        switch (kind_) {
            case Kind::MmapHuge: return "hugepage-mmap";
            case Kind::Mmap:     return "mmap";
            case Kind::Malloc:   return "pageable";
            case Kind::None:     return "none";
        }
        return "unknown";
    }

private:
    uint8_t* ptr_ = nullptr;
    size_t bytes_ = 0;
    Kind kind_ = Kind::None;
};

}  // namespace strata::qwen35

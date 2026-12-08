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
          mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
          kind_(std::exchange(other.kind_, Kind::None)) {}

    HostHugeBuffer& operator=(HostHugeBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0);
            mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
            kind_ = std::exchange(other.kind_, Kind::None);
        }
        return *this;
    }

    bool allocate(size_t bytes) {
        reset();
        if (bytes == 0) return true;

#if defined(__linux__)
        // Round mapped length up to a 2 MiB multiple and over-allocate by 2 MiB so both base and end
        // addresses are strictly 2 MiB-aligned (prevents trailing munmap EINVAL leaks and preserves
        // full Transparent HugePage coverage across the final 2 MiB chunk).
        constexpr size_t kHuge = 2ull << 20;
        if (bytes <= SIZE_MAX - (2 * kHuge - 1)) {
            const size_t mapped_bytes = (bytes + (kHuge - 1)) & ~(kHuge - 1);
            const size_t req = mapped_bytes + kHuge;
            void* raw = ::mmap(nullptr, req, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw != MAP_FAILED) {
                const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
                const uintptr_t aligned_addr = (raw_addr + (kHuge - 1)) & ~(kHuge - 1);
                const size_t lead = static_cast<size_t>(aligned_addr - raw_addr);
                const size_t trail = req - lead - mapped_bytes;
                if (lead > 0) (void) ::munmap(raw, lead);
                if (trail > 0) (void) ::munmap(reinterpret_cast<void*>(aligned_addr + mapped_bytes), trail);
                void* p = reinterpret_cast<void*>(aligned_addr);
                // Defer MADV_HUGEPAGE until after population (advise_hugepage_post_populate): on Linux distros
                // where transparent_hugepage/defrag=[madvise] (Ubuntu default), upfront MADV_HUGEPAGE on a 44 GiB
                // arena forces synchronous direct compaction on every 2 MiB page fault (>50% PSI -> systemd-oomd kill).
                ptr_ = static_cast<uint8_t*>(p);
                bytes_ = bytes;
                mapped_bytes_ = mapped_bytes;
                kind_ = Kind::Mmap;
                return true;
            }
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
        mapped_bytes_ = bytes;
        kind_ = Kind::Malloc;
        return true;
    }

    void reset() noexcept {
        if (!ptr_) {
            bytes_ = 0;
            mapped_bytes_ = 0;
            kind_ = Kind::None;
            return;
        }
#if defined(__linux__)
        if (kind_ == Kind::MmapHuge || kind_ == Kind::Mmap) {
            (void) ::munmap(ptr_, mapped_bytes_ ? mapped_bytes_ : bytes_);
        } else {
            std::free(ptr_);
        }
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr;
        bytes_ = 0;
        mapped_bytes_ = 0;
        kind_ = Kind::None;
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return bytes_; }
    Kind kind() const noexcept { return kind_; }

    /// Enable khugepaged THP collapse AFTER pages have been populated and GGUF file cache dropped,
    /// avoiding synchronous page-fault direct compaction stalls (systemd-oomd PSI kills) under defrag=[madvise].
    void advise_hugepage_post_populate() noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (ptr_ && mapped_bytes_ > 0 && (kind_ == Kind::Mmap || kind_ == Kind::MmapHuge)) {
            if (::madvise(ptr_, mapped_bytes_, MADV_HUGEPAGE) == 0) {
                kind_ = Kind::MmapHuge;
            }
        }
#endif
    }

    /// Advise the kernel to keep resident pages in RAM (prevents swap-out after long GGUF loads).
    void advise_willneed() noexcept {
        advise_hugepage_post_populate();
#if defined(__linux__) && defined(MADV_WILLNEED)
        if (ptr_ && mapped_bytes_ > 0 && (kind_ == Kind::MmapHuge || kind_ == Kind::Mmap)) {
            (void) ::madvise(ptr_, mapped_bytes_, MADV_WILLNEED);
        }
#endif
    }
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
    size_t mapped_bytes_ = 0;
    Kind kind_ = Kind::None;
};

}  // namespace strata::qwen35

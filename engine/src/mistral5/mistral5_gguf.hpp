#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::mistral5 {

struct GgufTensorEntry {
    std::string name;
    uint32_t ggml_type = 0; // 0=F32, 1=F16, 39=MXFP4_PACKED
    std::vector<uint64_t> dims;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
};

// Lightweight POSIX pread()-based GGUF v3 reader for Issue #16 parallel loading.
class GgufReader {
    int fd_ = -1;
    uint64_t data_offset_ = 0;
    uint64_t file_size_ = 0;
    std::unordered_map<std::string, std::string> kv_str_;
    std::unordered_map<std::string, GgufTensorEntry> tensors_;
    struct MappedRange { void* base = nullptr; size_t length = 0; };
    std::vector<MappedRange> mapped_ranges_;

    static bool read_exact(int fd, uint64_t& off, void* dst, size_t n) {
        if (n > 0 && off > (uint64_t)std::numeric_limits<int64_t>::max() - n) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd, p + done, n - done, (off_t)(off + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            done += (size_t)r;
        }
        off += n;
        return true;
    }

    static bool read_str(int fd, uint64_t& off, std::string& out, uint64_t file_size) {
        uint64_t len = 0;
        if (!read_exact(fd, off, &len, 8)) return false;
        if (len > (1ull << 30) || len > file_size || off > file_size || len > file_size - off) return false;
        try {
            out.resize((size_t)len);
        } catch (...) {
            return false;
        }
        if (len > 0 && !read_exact(fd, off, out.data(), (size_t)len)) return false;
        return true;
    }

    static bool skip_kv_val(int fd, uint64_t& off, uint32_t vtype, std::string* str_out,
                            uint64_t file_size, int depth = 0, uint32_t* u32_out = nullptr) {
        if (depth > 8 || off > file_size) return false;
        switch (vtype) {
            case 0: case 1: case 7:
                if (file_size - off < 1) return false;
                off += 1; return true;
            case 2: case 3:
                if (file_size - off < 2) return false;
                off += 2; return true;
            case 4: case 5: case 6:
                if (file_size - off < 4) return false;
                if (vtype == 4 && u32_out) {
                    uint32_t v = 0;
                    if (!read_exact(fd, off, &v, 4)) return false;
                    *u32_out = v;
                    return true;
                }
                off += 4; return true;
            case 10: case 11: case 12:
                if (file_size - off < 8) return false;
                off += 8; return true;
            case 8: {
                std::string s;
                if (!read_str(fd, off, s, file_size)) return false;
                if (str_out) *str_out = std::move(s);
                return true;
            }
            case 9: { // array
                uint32_t et = 0; uint64_t cnt = 0;
                if (!read_exact(fd, off, &et, 4) || !read_exact(fd, off, &cnt, 8)) return false;
                if (off > file_size || cnt > file_size - off) return false;
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!skip_kv_val(fd, off, et, nullptr, file_size, depth + 1)) return false;
                }
                return true;
            }
            default: return false;
        }
    }

public:
    GgufReader() = default;
    ~GgufReader() { close(); }
    GgufReader(const GgufReader&) = delete;
    GgufReader& operator=(const GgufReader&) = delete;

    void close() {
        for (auto& m : mapped_ranges_) {
            if (m.base && m.base != MAP_FAILED && m.length > 0) ::munmap(m.base, m.length);
        }
        mapped_ranges_.clear();
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        data_offset_ = 0;
        file_size_ = 0;
        kv_str_.clear();
        tensors_.clear();
    }

    bool open(const std::string& path, std::string& err) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) { err = "failed to open GGUF: " + path; return false; }
        struct stat st{};
        if (fstat(fd_, &st) != 0 || st.st_size < 24) {
            err = "truncated or unreadable GGUF: " + path;
            return false;
        }
        file_size_ = (uint64_t)st.st_size;
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);

        uint64_t off = 0;
        char magic[4];
        if (!read_exact(fd_, off, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "invalid GGUF magic";
            return false;
        }
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!read_exact(fd_, off, &ver, 4) || !read_exact(fd_, off, &n_tensors, 8) || !read_exact(fd_, off, &n_kv, 8)) {
            err = "truncated GGUF header";
            return false;
        }
        if (ver != 3) {
            err = "unsupported GGUF version " + std::to_string(ver) + " (expected 3)";
            return false;
        }
        if (n_kv > file_size_ / 12 + 1 || n_tensors > file_size_ / 28 + 1 ||
            n_kv > 10000000ull || n_tensors > 10000000ull) {
            err = "invalid GGUF counts";
            return false;
        }
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k;
            uint32_t vt = 0;
            if (!read_str(fd_, off, k, file_size_) || !read_exact(fd_, off, &vt, 4)) {
                err = "truncated GGUF KV";
                return false;
            }
            const bool is_alignment = (k == "general.alignment");
            if (is_alignment && vt != 4) {
                err = "invalid general.alignment type in GGUF metadata";
                return false;
            }
            std::string sv;
            uint32_t u32v = 0;
            if (!skip_kv_val(fd_, off, vt, (vt == 8) ? &sv : nullptr, file_size_, 0,
                             is_alignment ? &u32v : nullptr)) {
                err = "unsupported GGUF KV type";
                return false;
            }
            if (off > file_size_) { err = "truncated GGUF KV"; return false; }
            if (vt == 8) kv_str_.emplace(std::move(k), std::move(sv));
            if (is_alignment) {
                if (u32v == 0 || (u32v & (u32v - 1u)) != 0 || u32v > (1u << 30)) {
                    err = "invalid general.alignment in GGUF: " + std::to_string(u32v);
                    return false;
                }
                alignment = u32v;
            }
        }

        if (n_tensors > 10000000ull) { err = "too many GGUF tensors"; return false; }
        std::vector<GgufTensorEntry> list;
        try { list.reserve((size_t)n_tensors); } catch (...) { err = "out of memory reading GGUF"; return false; }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorEntry e;
            uint32_t ndim = 0;
            if (!read_str(fd_, off, e.name, file_size_) || !read_exact(fd_, off, &ndim, 4)) {
                err = "truncated GGUF tensor entry";
                return false;
            }
            if (ndim == 0 || ndim > 8) { err = "invalid GGUF tensor ndim"; return false; }
            e.dims.resize(ndim);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < ndim; ++d) {
                if (!read_exact(fd_, off, &e.dims[d], 8)) { err = "truncated GGUF dims"; return false; }
                if (e.dims[d] != 0 && ne > std::numeric_limits<uint64_t>::max() / e.dims[d]) {
                    err = "GGUF tensor dims overflow";
                    return false;
                }
                ne *= e.dims[d];
            }
            if (!read_exact(fd_, off, &e.ggml_type, 4) || !read_exact(fd_, off, &e.file_offset, 8)) {
                err = "truncated GGUF tensor meta";
                return false;
            }
            if (e.ggml_type == 0) {
                if (ne > std::numeric_limits<uint64_t>::max() / 4) { err = "GGUF tensor size overflow"; return false; }
                e.nbytes = ne * 4;
            } else if (e.ggml_type == 1) {
                if (ne > std::numeric_limits<uint64_t>::max() / 2) { err = "GGUF tensor size overflow"; return false; }
                e.nbytes = ne * 2;
            } else if (e.ggml_type == 30) {
                if (ne > std::numeric_limits<uint64_t>::max() / 2) { err = "GGUF tensor size overflow"; return false; }
                e.nbytes = ne * 2; // BF16
            } else if (e.ggml_type == 39) {
                e.nbytes = ne; // pre-packed byte length (dims = [byte_count])
            } else {
                err = "unsupported GGUF tensor type " + std::to_string(e.ggml_type) + " for " + e.name;
                return false;
            }
            list.push_back(std::move(e));
        }
        if (off > file_size_) { err = "truncated GGUF header"; return false; }
        if (off > std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
            err = "truncated GGUF data section";
            return false;
        }
        data_offset_ = (off + (alignment - 1)) & ~(alignment - 1);
        if (data_offset_ > file_size_) { err = "truncated GGUF data section"; return false; }
        for (auto& e : list) {
            if (e.file_offset > file_size_ - data_offset_) {
                err = "GGUF tensor offset out of bounds: " + e.name;
                return false;
            }
            e.file_offset += data_offset_;
            if (e.nbytes > file_size_ - e.file_offset) {
                err = "GGUF tensor data out of bounds: " + e.name;
                return false;
            }
            tensors_.emplace(e.name, std::move(e));
        }
        return true;
    }

    const std::string* kv_str(const std::string& k) const {
        auto it = kv_str_.find(k);
        return it == kv_str_.end() ? nullptr : &it->second;
    }

    const GgufTensorEntry* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    // Thread-safe pread() of tensor bytes into dst (zero lock contention across loader threads!).
    bool read_tensor(const GgufTensorEntry& e, void* dst) const {
        if (fd_ < 0) return false;
        if (e.file_offset > file_size_ || e.nbytes > file_size_ - e.file_offset) return false;
        if (e.nbytes > 0 && !dst) return false;
        return read_bytes_range(e.file_offset, dst, e.nbytes);
    }

    // Thread-safe pread() of an arbitrary byte range inside the GGUF file.
    bool read_bytes_range(uint64_t file_offset, void* dst, uint64_t nbytes) const {
        if (fd_ < 0) return false;
        if (file_offset > file_size_ || nbytes > file_size_ - file_offset) return false;
        if (nbytes > 0 && !dst) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < (size_t)nbytes) {
            ssize_t r = ::pread(fd_, p + done, (size_t)(nbytes - done), (off_t)(file_offset + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    // Map a read-only byte range of the GGUF file (Issue #151). The returned pointer stays valid
    // until close()/destruction; used to reference tok_embeddings directly without a host copy.
    bool mmap_range(uint64_t file_offset, uint64_t nbytes, const uint8_t*& out, std::string& err) {
        out = nullptr;
        if (fd_ < 0) { err = "GGUF reader is not open"; return false; }
        if (file_offset > file_size_ || nbytes > file_size_ - file_offset) {
            err = "GGUF mmap range out of bounds";
            return false;
        }
        if (nbytes == 0) return true;
        const long pgsz = ::sysconf(_SC_PAGESIZE);
        const uint64_t page = (pgsz > 0) ? (uint64_t)pgsz : 4096ull;
        const uint64_t aligned_off = file_offset - (file_offset % page);
        const uint64_t delta = file_offset - aligned_off;
        if (nbytes > (uint64_t)std::numeric_limits<size_t>::max() - delta) {
            err = "GGUF mmap range too large";
            return false;
        }
        if (aligned_off > (uint64_t)std::numeric_limits<off_t>::max()) {
            err = "GGUF mmap offset out of range";
            return false;
        }
        const size_t map_len = (size_t)(delta + nbytes);
        void* p = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd_, (off_t)aligned_off);
        if (p == MAP_FAILED) {
            err = std::string("mmap failed for GGUF tensor range: ") + std::strerror(errno);
            return false;
        }
        try {
            mapped_ranges_.push_back({p, map_len});
        } catch (...) {
            ::munmap(p, map_len);
            err = "out of memory recording GGUF mapping";
            return false;
        }
        out = static_cast<const uint8_t*>(p) + delta;
        return true;
    }

    void advise_dontneed() const {
        if (fd_ >= 0) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    }

    // Drop page cache for the GGUF file while keeping the pages covering [keep_offset,
    // keep_offset + keep_nbytes) resident for the zero-copy tok_embeddings mapping.
    void advise_dontneed_excluding(uint64_t keep_offset, uint64_t keep_nbytes) const {
        if (fd_ < 0) return;
        if (keep_nbytes == 0 || keep_offset >= file_size_) {
            advise_dontneed();
            return;
        }
        const long pgsz = ::sysconf(_SC_PAGESIZE);
        const uint64_t page = (pgsz > 0) ? (uint64_t)pgsz : 4096ull;
        const uint64_t keep_end = (keep_nbytes > file_size_ - keep_offset)
                                      ? file_size_ : keep_offset + keep_nbytes;
        const uint64_t lo = keep_offset - (keep_offset % page);
        uint64_t hi = keep_end;
        if (hi % page != 0) {
            const uint64_t rem = page - (hi % page);
            hi = (hi > std::numeric_limits<uint64_t>::max() - rem)
                     ? std::numeric_limits<uint64_t>::max() : hi + rem;
        }
        if (hi > file_size_) hi = file_size_;
        if (lo > 0) (void)::posix_fadvise(fd_, 0, (off_t)lo, POSIX_FADV_DONTNEED);
        if (hi < file_size_) (void)::posix_fadvise(fd_, (off_t)hi, (off_t)(file_size_ - hi), POSIX_FADV_DONTNEED);
    }
};

} // namespace strata::mistral5

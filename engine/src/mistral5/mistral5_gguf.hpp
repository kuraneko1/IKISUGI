#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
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
    std::unordered_map<std::string, std::string> kv_str_;
    std::unordered_map<std::string, GgufTensorEntry> tensors_;

    static bool read_exact(int fd, uint64_t& off, void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd, p + done, n - done, (off_t)(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += (size_t)r;
        }
        off += n;
        return true;
    }

    static bool read_str(int fd, uint64_t& off, std::string& out) {
        uint64_t len = 0;
        if (!read_exact(fd, off, &len, 8)) return false;
        if (len > (1ull << 30)) return false;
        out.resize((size_t)len);
        if (len > 0 && !read_exact(fd, off, out.data(), (size_t)len)) return false;
        return true;
    }

    static bool skip_kv_val(int fd, uint64_t& off, uint32_t vtype, std::string* str_out) {
        switch (vtype) {
            case 0: case 1: case 7: off += 1; return true;
            case 2: case 3: off += 2; return true;
            case 4: case 5: case 6: off += 4; return true;
            case 10: case 11: case 12: off += 8; return true;
            case 8: {
                std::string s;
                if (!read_str(fd, off, s)) return false;
                if (str_out) *str_out = std::move(s);
                return true;
            }
            case 9: { // array
                uint32_t et = 0; uint64_t cnt = 0;
                if (!read_exact(fd, off, &et, 4) || !read_exact(fd, off, &cnt, 8)) return false;
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!skip_kv_val(fd, off, et, nullptr)) return false;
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
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    bool open(const std::string& path, std::string& err) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) { err = "failed to open GGUF: " + path; return false; }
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
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k;
            uint32_t vt = 0;
            if (!read_str(fd_, off, k) || !read_exact(fd_, off, &vt, 4)) {
                err = "truncated GGUF KV";
                return false;
            }
            std::string sv;
            if (!skip_kv_val(fd_, off, vt, (vt == 8) ? &sv : nullptr)) {
                err = "unsupported GGUF KV type";
                return false;
            }
            if (vt == 8) kv_str_.emplace(std::move(k), std::move(sv));
        }

        std::vector<GgufTensorEntry> list;
        list.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorEntry e;
            uint32_t ndim = 0;
            if (!read_str(fd_, off, e.name) || !read_exact(fd_, off, &ndim, 4)) {
                err = "truncated GGUF tensor entry";
                return false;
            }
            e.dims.resize(ndim);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < ndim; ++d) {
                if (!read_exact(fd_, off, &e.dims[d], 8)) { err = "truncated GGUF dims"; return false; }
                ne *= e.dims[d];
            }
            if (!read_exact(fd_, off, &e.ggml_type, 4) || !read_exact(fd_, off, &e.file_offset, 8)) {
                err = "truncated GGUF tensor meta";
                return false;
            }
            if (e.ggml_type == 0) e.nbytes = ne * 4;
            else if (e.ggml_type == 1) e.nbytes = ne * 2;
            else e.nbytes = ne; // MXFP4_PACKED byte length
            list.push_back(std::move(e));
        }
        data_offset_ = (off + 31ull) & ~31ull;
        for (auto& e : list) {
            e.file_offset += data_offset_;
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
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < e.nbytes) {
            ssize_t r = ::pread(fd_, p + done, (size_t)(e.nbytes - done), (off_t)(e.file_offset + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    void advise_dontneed() const {
        if (fd_ >= 0) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    }
};

} // namespace strata::mistral5

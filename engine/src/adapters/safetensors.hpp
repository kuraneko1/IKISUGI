#pragma once
// src/adapters/safetensors.hpp - the header of a .safetensors file, for the adapters that are distributed as one.
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace strata::adapters {

struct SfTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off_begin = 0;
    size_t off_end = 0;
};

/// The tensors of the file at `path` in `out`, the data section in `file_buf`.  Minimal, no dependency.
inline bool parse_safetensors(const std::string& path, std::vector<uint8_t>& file_buf,
                              std::map<std::string, SfTensor>& out, size_t& data_base, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { err = "cannot open " + path; return false; }
    const size_t fsize = (size_t) ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (fsize < 16) { err = "file too small"; return false; }
    uint64_t hlen = 0;
    ifs.read((char*) &hlen, 8);
    if (8 + hlen > fsize) { err = "invalid safetensors header_len"; return false; }
    std::string hdr(hlen, '\0');
    ifs.read(hdr.data(), (std::streamsize) hlen);
    data_base = 8 + (size_t) hlen;

    file_buf.resize(fsize - data_base);
    ifs.read((char*) file_buf.data(), (std::streamsize) file_buf.size());

    // Simple JSON object parser for safetensors header
    size_t p = 0;
    auto skip_ws = [&]() { while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\n' || hdr[p] == '\r' || hdr[p] == '\t')) ++p; };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (p >= hdr.size() || hdr[p] != '"') return "";
        ++p;
        std::string s;
        while (p < hdr.size() && hdr[p] != '"') {
            if (hdr[p] == '\\' && p + 1 < hdr.size()) ++p;
            s.push_back(hdr[p++]);
        }
        if (p < hdr.size()) ++p;
        return s;
    };
    auto parse_int = [&]() -> int64_t {
        skip_ws();
        int64_t v = 0;
        while (p < hdr.size() && hdr[p] >= '0' && hdr[p] <= '9') { v = v * 10 + (hdr[p++] - '0'); }
        return v;
    };
    auto skip_val = [&]() {
        skip_ws();
        if (p >= hdr.size()) return;
        if (hdr[p] == '"') { parse_str(); return; }
        if (hdr[p] == '{' || hdr[p] == '[') {
            int depth = 0;
            bool in_s = false;
            do {
                if (hdr[p] == '"' && (p == 0 || hdr[p - 1] != '\\')) in_s = !in_s;
                else if (!in_s && (hdr[p] == '{' || hdr[p] == '[')) ++depth;
                else if (!in_s && (hdr[p] == '}' || hdr[p] == ']')) --depth;
                ++p;
            } while (p < hdr.size() && depth > 0);
            return;
        }
        while (p < hdr.size() && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']') ++p;
    };

    skip_ws();
    if (p >= hdr.size() || hdr[p] != '{') { err = "bad JSON"; return false; }
    ++p;
    while (p < hdr.size()) {
        skip_ws();
        if (hdr[p] == '}') break;
        std::string key = parse_str();
        skip_ws();
        if (p < hdr.size() && hdr[p] == ':') ++p;
        if (key == "__metadata__") {
            skip_val();
        } else {
            skip_ws();
            if (p >= hdr.size() || hdr[p] != '{') { err = "expected obj for " + key; return false; }
            ++p;
            SfTensor t;
            while (p < hdr.size()) {
                skip_ws();
                if (hdr[p] == '}') { ++p; break; }
                std::string fk = parse_str();
                skip_ws();
                if (p < hdr.size() && hdr[p] == ':') ++p;
                if (fk == "dtype") {
                    t.dtype = parse_str();
                } else if (fk == "shape") {
                    skip_ws(); ++p; // '['
                    while (p < hdr.size()) {
                        skip_ws();
                        if (hdr[p] == ']') { ++p; break; }
                        t.shape.push_back(parse_int());
                        skip_ws();
                        if (p < hdr.size() && hdr[p] == ',') ++p;
                    }
                } else if (fk == "data_offsets") {
                    skip_ws(); ++p; // '['
                    t.off_begin = (size_t) parse_int();
                    skip_ws(); if (p < hdr.size() && hdr[p] == ',') ++p;
                    t.off_end = (size_t) parse_int();
                    skip_ws(); if (p < hdr.size() && hdr[p] == ']') ++p;
                } else {
                    skip_val();
                }
                skip_ws();
                if (p < hdr.size() && hdr[p] == ',') ++p;
            }
            out[key] = std::move(t);
        }
        skip_ws();
        if (p < hdr.size() && hdr[p] == ',') ++p;
    }
    for (const auto& kv : out) {
        if (kv.second.off_begin > kv.second.off_end || kv.second.off_end > file_buf.size()) {
            err = path + ": tensor " + kv.first + " is not inside the file";
            return false;
        }
    }
    return true;
}

}  // namespace strata::adapters

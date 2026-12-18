#pragma once

#include "strata/mistral5/engine.hpp"
#include "mistral5_safetensors.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::mistral5 {

inline void json_escape_into(std::string_view s, std::string& o) {
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o.push_back((char)c);
                }
        }
    }
}

inline std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    json_escape_into(s, o);
    return o;
}

inline void base64_decode_span(std::string_view in, std::string& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        int8_t d = T[c];
        if (d == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) + (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
}

inline std::string base64_decode_bytes(const std::string& in) {
    std::string out;
    base64_decode_span(in, out);
    return out;
}

inline bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

inline void send_http_response(int fd, int code, const char* status, const char* ctype,
                               const char* body, size_t body_len) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Connection: close\r\n\r\n",
        code, status, ctype, body_len);
    if (n < 0) return;
    if ((size_t)n >= sizeof(hdr)) {
        std::string hbuf((size_t)n + 1, '\0');
        std::snprintf(hbuf.data(), hbuf.size(),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: %s\r\n"
            "Content-Length: %zu\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Connection: close\r\n\r\n",
            code, status, ctype, body_len);
        hbuf.resize((size_t)n);
        if (!send_str(fd, hbuf)) return;
    } else {
        if (!send_all(fd, hdr, (size_t)n)) return;
    }
    if (body_len > 0 && !send_all(fd, body, body_len)) return;
}

inline void send_http_response(int fd, int code, const char* status, const char* ctype,
                               std::string_view body) {
    send_http_response(fd, code, status, ctype, body.data(), body.size());
}

inline const char* guess_mime_type(const std::string& path) {
    auto ends_with = [&](const char* suf) {
        size_t sl = std::strlen(suf);
        return path.size() >= sl && path.compare(path.size() - sl, sl, suf) == 0;
    };
    if (ends_with(".html") || ends_with(".htm")) return "text/html; charset=utf-8";
    if (ends_with(".js") || ends_with(".mjs"))   return "application/javascript; charset=utf-8";
    if (ends_with(".css"))   return "text/css; charset=utf-8";
    if (ends_with(".svg"))   return "image/svg+xml";
    if (ends_with(".json"))  return "application/json; charset=utf-8";
    if (ends_with(".png"))   return "image/png";
    if (ends_with(".jpg") || ends_with(".jpeg")) return "image/jpeg";
    if (ends_with(".webp"))  return "image/webp";
    if (ends_with(".woff2")) return "font/woff2";
    if (ends_with(".woff"))  return "font/woff";
    if (ends_with(".ttf"))   return "font/ttf";
    return "application/octet-stream";
}

// Bounded content cache for static WebUI files. Entries are keyed by the
// canonical path and revalidated against stat() metadata on every request, so
// an updated file is re-read. Extra path containment checks still run per
// request in serve_static_file().
struct StaticFileCache {
    static constexpr size_t kMaxEntryBytes = 4u * 1024u * 1024u;
    static constexpr size_t kMaxTotalBytes = 32u * 1024u * 1024u;
    static constexpr size_t kMaxEntries = 256;

    struct Entry {
        uint64_t dev = 0;
        uint64_t ino = 0;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;
        int64_t ctime_sec = 0;
        int64_t ctime_nsec = 0;
        int64_t size = 0;
        std::shared_ptr<const std::string> body;
    };

    std::mutex mu;
    std::string cached_root_dir;
    std::string cached_root_real;
    bool root_ok = false;
    std::unordered_map<std::string, Entry> entries;
    size_t total_bytes = 0;

    // Returns false if the directory cannot be resolved. Only successful
    // resolutions are cached.
    bool canonical_root(const std::string& webui_dir, std::string& out) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (root_ok && cached_root_dir == webui_dir) {
                out = cached_root_real;
                return true;
            }
        }
        char real_web[4096];
        if (!::realpath(webui_dir.c_str(), real_web)) return false;
        std::string root(real_web);
        if (!root.empty() && root.back() == '/') root.pop_back();
        {
            std::lock_guard<std::mutex> lk(mu);
            cached_root_dir = webui_dir;
            cached_root_real = root;
            root_ok = true;
        }
        out = std::move(root);
        return true;
    }

    static bool matches(const Entry& e, const struct stat& st) {
        return e.dev == (uint64_t)st.st_dev &&
               e.ino == (uint64_t)st.st_ino &&
               e.mtime_sec == (int64_t)st.st_mtim.tv_sec &&
               e.mtime_nsec == (int64_t)st.st_mtim.tv_nsec &&
               e.ctime_sec == (int64_t)st.st_ctim.tv_sec &&
               e.ctime_nsec == (int64_t)st.st_ctim.tv_nsec &&
               e.size == (int64_t)st.st_size;
    }

    std::shared_ptr<const std::string> lookup(const std::string& key, const struct stat& st) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = entries.find(key);
        if (it == entries.end() || !matches(it->second, st)) return nullptr;
        return it->second.body;
    }

    void store(const std::string& key, const struct stat& st,
               std::shared_ptr<const std::string> body) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = entries.find(key);
        if (it != entries.end()) {
            total_bytes -= it->second.body ? it->second.body->size() : 0;
            entries.erase(it);
        }
        Entry e;
        e.dev = (uint64_t)st.st_dev;
        e.ino = (uint64_t)st.st_ino;
        e.mtime_sec = (int64_t)st.st_mtim.tv_sec;
        e.mtime_nsec = (int64_t)st.st_mtim.tv_nsec;
        e.ctime_sec = (int64_t)st.st_ctim.tv_sec;
        e.ctime_nsec = (int64_t)st.st_ctim.tv_nsec;
        e.size = (int64_t)st.st_size;
        e.body = std::move(body);
        total_bytes += e.body->size();
        entries.emplace(key, std::move(e));
        if (entries.size() > kMaxEntries || total_bytes > kMaxTotalBytes) {
            for (auto it2 = entries.begin(); it2 != entries.end();) {
                if (it2->first != key &&
                    (entries.size() > kMaxEntries || total_bytes > kMaxTotalBytes)) {
                    total_bytes -= it2->second.body ? it2->second.body->size() : 0;
                    it2 = entries.erase(it2);
                } else {
                    ++it2;
                }
            }
        }
    }
};

inline bool serve_static_file(int fd, const std::string& webui_dir, const std::string& req_path,
                              StaticFileCache* cache = nullptr) {
    if (webui_dir.empty()) return false;
    std::string rel = req_path;
    auto qpos = rel.find('?');
    if (qpos != std::string::npos) rel = rel.substr(0, qpos);
    if (rel == "/" || rel.empty()) rel = "/index.html";
    if (rel.rfind("/web/", 0) == 0) rel = rel.substr(4);
    if (rel.find("..") != std::string::npos || rel.find('\\') != std::string::npos ||
        rel.find('\0') != std::string::npos) return false;
    std::string full = webui_dir + rel;
    char real_full[4096];
    if (!::realpath(full.c_str(), real_full)) return false;
    std::string web_root;
    if (cache) {
        if (!cache->canonical_root(webui_dir, web_root)) return false;
    } else {
        char real_web[4096];
        if (!::realpath(webui_dir.c_str(), real_web)) return false;
        web_root.assign(real_web);
        if (!web_root.empty() && web_root.back() == '/') web_root.pop_back();
    }
    std::string full_real(real_full);
    if (full_real.compare(0, web_root.size(), web_root) != 0 ||
        (full_real.size() > web_root.size() && full_real[web_root.size()] != '/')) {
        return false;
    }
    struct stat st{};
    if (::stat(full_real.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
    const char* mime = guess_mime_type(full);
    std::shared_ptr<const std::string> cached;
    if (cache) cached = cache->lookup(full_real, st);
    if (cached) {
        send_http_response(fd, 200, "OK", mime, *cached);
        return true;
    }
    std::ifstream ifs(full_real, std::ios::binary);
    if (!ifs) return false;
    std::string content;
    if (st.st_size > 0) {
        content.resize((size_t)st.st_size);
        if (!ifs.read(content.data(), (std::streamsize)content.size())) return false;
    }
    if (cache && content.size() <= StaticFileCache::kMaxEntryBytes) {
        auto sp = std::make_shared<const std::string>(std::move(content));
        cache->store(full_real, st, sp);
        send_http_response(fd, 200, "OK", mime, *sp);
    } else {
        send_http_response(fd, 200, "OK", mime, content);
    }
    return true;
}

inline std::string strip_think_blocks(const std::string& s) {
    std::string out = s;
    while (true) {
        size_t a = out.find("[THINK]");
        if (a == std::string::npos) break;
        size_t b = out.find("[/THINK]", a + 7);
        if (b == std::string::npos) {
            out.erase(a);
            break;
        }
        size_t end = b + 8;
        while (end < out.size() && (out[end] == ' ' || out[end] == '\n' || out[end] == '\r')) ++end;
        out.erase(a, end - a);
    }
    return out;
}

inline void json_stringify_into(const JsonVal& v, std::string& out) {
    switch (v.type) {
        case JsonVal::J_NULL: out += "null"; return;
        case JsonVal::J_BOOL: out += (v.b ? "true" : "false"); return;
        case JsonVal::J_NUM: {
            char buf[64];
            if (!std::isfinite(v.num)) { out += "null"; return; }
            if (v.num == std::floor(v.num) && std::fabs(v.num) < 9007199254740992.0) {
                std::snprintf(buf, sizeof(buf), "%lld", (long long)v.num);
            } else {
                std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            }
            out += buf;
            return;
        }
        case JsonVal::J_STR:
            out.push_back('"');
            json_escape_into(v.str, out);
            out.push_back('"');
            return;
        case JsonVal::J_ARR:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                json_stringify_into(v.arr[i], out);
            }
            out.push_back(']');
            return;
        case JsonVal::J_OBJ: {
            out.push_back('{');
            std::vector<const std::string*> keys;
            keys.reserve(v.obj.size());
            for (const auto& kv : v.obj) keys.push_back(&kv.first);
            std::sort(keys.begin(), keys.end(), [](const std::string* a, const std::string* b) { return *a < *b; });
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i > 0) out.push_back(',');
                out.push_back('"');
                json_escape_into(*keys[i], out);
                out += "\":";
                json_stringify_into(v.obj.at(*keys[i]), out);
            }
            out.push_back('}');
            return;
        }
    }
    out += "null";
}

inline std::string json_stringify(const JsonVal& v) {
    std::string out;
    out.reserve(256);
    json_stringify_into(v, out);
    return out;
}

inline std::string make_tool_call_id() {
    static std::atomic<uint64_t> seq{1};
    static const char kAlnum[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    uint64_t n = seq.fetch_add(1, std::memory_order_relaxed) ^
                 ((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFull) * 2654435761ull;
    std::string id(9, '0');
    for (int i = 8; i >= 0; --i) {
        id[(size_t)i] = kAlnum[n % 62ull];
        n /= 62ull;
    }
    return id;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

// Finds the end offset (exclusive) of a JSON value starting at pos (skipping leading whitespace).
// Returns std::string::npos if incomplete/unbalanced.
inline size_t find_json_value_end(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace((unsigned char)s[pos])) ++pos;
    if (pos >= s.size()) return std::string::npos;
    char open = s[pos];
    if (open == '{' || open == '[') {
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (size_t i = pos; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (esc) { esc = false; continue; }
                if (c == '\\') { esc = true; continue; }
                if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') {
                --depth;
                if (depth == 0) return i + 1;
            }
        }
        return std::string::npos;
    }
    return std::string::npos;
}

// Parses one or more Tekken v15/v11 tool calls from text starting at (or containing) "[TOOL_CALLS]".
// Supports both "[TOOL_CALLS]<name>[ARGS]{json}" and "[TOOL_CALLS]<name>[CALL_ID]<id>[ARGS]{json}".
inline std::vector<ParsedToolCall> parse_tekken_tool_calls(const std::string& raw) {
    std::vector<ParsedToolCall> calls;
    size_t pos = 0;
    while (true) {
        size_t tc = raw.find("[TOOL_CALLS]", pos);
        if (tc == std::string::npos) break;
        size_t cur = tc + 12;
        size_t next_tc = raw.find("[TOOL_CALLS]", cur);
        size_t args_pos = raw.find("[ARGS]", cur);
        if (args_pos == std::string::npos || (next_tc != std::string::npos && args_pos > next_tc)) {
            pos = (next_tc != std::string::npos) ? next_tc : raw.size();
            continue;
        }
        std::string head = raw.substr(cur, args_pos - cur);
        std::string name = head;
        std::string id;
        size_t cid_pos = head.find("[CALL_ID]");
        if (cid_pos != std::string::npos) {
            name = head.substr(0, cid_pos);
            id = head.substr(cid_pos + 9);
        }
        auto trim = [](std::string& x) {
            size_t a = x.find_first_not_of(" \t\r\n");
            size_t b = x.find_last_not_of(" \t\r\n");
            if (a == std::string::npos) x.clear();
            else x = x.substr(a, b - a + 1);
        };
        trim(name);
        trim(id);
        if (id.empty()) id = make_tool_call_id();

        size_t arg_start = args_pos + 6;
        size_t arg_end = find_json_value_end(raw, arg_start);
        if (arg_end == std::string::npos) {
            arg_end = (next_tc != std::string::npos) ? next_tc : raw.size();
        }
        std::string args = raw.substr(arg_start, arg_end - arg_start);
        trim(args);
        if (args.empty()) args = "{}";
        if (!name.empty()) {
            calls.push_back({id, name, args});
        }
        pos = arg_end;
    }
    return calls;
}

inline void format_tool_calls_json_into(const std::vector<ParsedToolCall>& calls, std::string& out) {
    out += "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out += ",";
        out += "{\"id\":\"";
        json_escape_into(calls[i].id, out);
        out += "\",\"type\":\"function\",\"function\":{\"name\":\"";
        json_escape_into(calls[i].name, out);
        out += "\",\"arguments\":\"";
        json_escape_into(calls[i].arguments, out);
        out += "\"}}";
    }
    out += "]";
}

inline std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls) {
    std::string out;
    out.reserve(32 + calls.size() * 64);
    format_tool_calls_json_into(calls, out);
    return out;
}

// Extracts text + optional last data:image/...;base64,... image from OpenAI messages array,
// injecting Tekken v15 [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS], assistant [TOOL_CALLS]...[ARGS]...,
// and [TOOL_RESULTS]...[/TOOL_RESULTS] turns.
inline std::string format_mistral_chat_prompt(const JsonVal& messages,
                                              const std::string& reasoning_effort,
                                              bool strip_hist_think,
                                              std::string& out_image_data_uri,
                                              int* out_image_count = nullptr,
                                              const JsonVal* tools = nullptr,
                                              const JsonVal* tool_choice = nullptr) {
    std::string prompt;
    out_image_data_uri.clear();
    if (out_image_count) *out_image_count = 0;
    if (messages.type != JsonVal::J_ARR) return prompt;

    auto extract_content = [&](const JsonVal& c, bool capture_image) -> std::string {
        if (c.type == JsonVal::J_STR) return c.as_str();
        if (c.type == JsonVal::J_ARR) {
            std::string txt;
            for (const auto& part : c.arr) {
                const std::string& ptype = part["type"].str;
                if (ptype == "text") {
                    if (!txt.empty()) txt += "\n";
                    const JsonVal& tv = part["text"];
                    if (tv.type == JsonVal::J_STR) txt += tv.str;
                } else if (capture_image && ptype == "image_url") {
                    const JsonVal& urlv = part["image_url"]["url"];
                    if (urlv.type == JsonVal::J_STR && !urlv.str.empty()) {
                        out_image_data_uri = urlv.str;
                        if (out_image_count) ++(*out_image_count);
                    }
                }
            }
            return txt;
        }
        return "";
    };

    // Build [AVAILABLE_TOOLS] block if tools are provided and tool_choice != "none"
    std::string tools_block;
    bool disable_tools = (tool_choice && tool_choice->type == JsonVal::J_STR && tool_choice->as_str() == "none");
    if (!disable_tools && tools && tools->type == JsonVal::J_ARR && !tools->arr.empty()) {
        std::string forced_name;
        if (tool_choice && tool_choice->type == JsonVal::J_OBJ && (*tool_choice)["type"].as_str() == "function") {
            forced_name = (*tool_choice)["function"]["name"].as_str();
        }
        if (!forced_name.empty()) {
            JsonVal filtered;
            filtered.type = JsonVal::J_ARR;
            for (const auto& t : tools->arr) {
                if (t["function"]["name"].as_str() == forced_name) filtered.arr.push_back(t);
            }
            tools_block = "[AVAILABLE_TOOLS]" + json_stringify(filtered.arr.empty() ? *tools : filtered) + "[/AVAILABLE_TOOLS]";
        } else {
            tools_block = "[AVAILABLE_TOOLS]" + json_stringify(*tools) + "[/AVAILABLE_TOOLS]";
        }
    }

    for (const auto& m : messages.arr) {
        std::string role = m["role"].as_str();
        if (role == "system" || role == "developer") {
            prompt += "[SYSTEM_PROMPT]" + extract_content(m["content"], false) + "[/SYSTEM_PROMPT]";
        }
    }
    bool emitted_settings = false;
    bool emitted_tools = false;
    auto emit_preamble = [&]() {
        if (!emitted_settings && !reasoning_effort.empty() && reasoning_effort != "off") {
            std::string eff = reasoning_effort;
            if (eff == "true") eff = "low";
            else if (eff == "false") eff = "none";
            prompt += "[MODEL_SETTINGS]{\"reasoning_effort\":\"" + json_escape(eff) + "\"}[/MODEL_SETTINGS]";
            emitted_settings = true;
        }
        if (!emitted_tools && !tools_block.empty()) {
            prompt += tools_block;
            emitted_tools = true;
        }
    };

    for (const auto& m : messages.arr) {
        std::string role = m["role"].as_str();
        if (role == "user") {
            emit_preamble();
            std::string content = extract_content(m["content"], true);
            prompt += "[INST]" + content + "[/INST]";
        } else if (role == "assistant") {
            std::string content = extract_content(m["content"], false);
            if (strip_hist_think) content = strip_think_blocks(content);
            prompt += content;
            if (m.has("tool_calls") && m["tool_calls"].type == JsonVal::J_ARR) {
                for (const auto& tc : m["tool_calls"].arr) {
                    const JsonVal& fn = tc["function"];
                    std::string name = fn["name"].as_str();
                    if (name.empty()) continue;
                    const JsonVal& arg_v = fn["arguments"];
                    std::string args = (arg_v.type == JsonVal::J_STR) ? arg_v.as_str() : json_stringify(arg_v);
                    if (args.empty()) args = "{}";
                    prompt += "[TOOL_CALLS]" + name + "[ARGS]" + args;
                }
            }
            prompt += "</s>";
        } else if (role == "tool" || role == "tool_results") {
            std::string content = extract_content(m["content"], false);
            prompt += "[TOOL_RESULTS]" + content + "[/TOOL_RESULTS]";
        }
    }
    return prompt;
}

// Decode a data:image/...;base64,... URI directly into raw encoded-image bytes.
inline bool decode_data_uri_image(std::string_view uri, std::string& out_bytes) {
    out_bytes.clear();
    const size_t comma = uri.find(',');
    if (uri.rfind("data:", 0) != 0 || comma == std::string_view::npos || comma < 12) return false;
    const std::string_view meta = uri.substr(5, comma - 5);
    if (meta.rfind("image/", 0) != 0 || meta.size() < 7 ||
        meta.compare(meta.size() - 7, 7, ";base64") != 0) return false;
    base64_decode_span(uri.substr(comma + 1), out_bytes);
    return !out_bytes.empty();
}

// Streaming [THINK] ... [/THINK] and [TOOL_CALLS]<name>[ARGS]{json} parser for OpenAI SSE & non-streaming.
struct ThinkStreamSplitter {
    enum State { S_CONTENT, S_THINK, S_TOOL_CALLS };
    State state = S_CONTENT;
    std::string pending;
    std::string tool_buf;
    int tool_call_index = 0;

    // Returns 1..4 for a complete valid UTF-8 sequence starting at i,
    // 0 for an incomplete but still-valid prefix at the end of s, and -1 for invalid bytes.
    static int utf8_seq_status(const std::string& s, size_t i) {
        const size_t n = s.size();
        const unsigned char c = (unsigned char)s[i];
        auto cont = [&](size_t k) {
            return k < n && ((unsigned char)s[k] & 0xC0) == 0x80;
        };
        if (c < 0x80) return 1;
        if (c >= 0xC2 && c <= 0xDF) {
            if (i + 1 >= n) return 0;
            return cont(i + 1) ? 2 : -1;
        }
        if (c >= 0xE0 && c <= 0xEF) {
            if (i + 1 >= n) return 0;
            const unsigned char b1 = (unsigned char)s[i + 1];
            if (c == 0xE0) { if (b1 < 0xA0 || b1 > 0xBF) return -1; }        // no 3-byte overlong
            else if (c == 0xED) { if (b1 < 0x80 || b1 > 0x9F) return -1; }   // no UTF-16 surrogates
            else if (b1 < 0x80 || b1 > 0xBF) return -1;
            if (i + 2 >= n) return 0;
            return cont(i + 2) ? 3 : -1;
        }
        if (c >= 0xF0 && c <= 0xF4) {
            if (i + 1 >= n) return 0;
            const unsigned char b1 = (unsigned char)s[i + 1];
            if (c == 0xF0) { if (b1 < 0x90 || b1 > 0xBF) return -1; }        // no 4-byte overlong
            else if (c == 0xF4) { if (b1 < 0x80 || b1 > 0x8F) return -1; }   // no > U+10FFFF
            else if (b1 < 0x80 || b1 > 0xBF) return -1;
            if (i + 2 >= n) return 0;
            if (!cont(i + 2)) return -1;
            if (i + 3 >= n) return 0;
            return cont(i + 3) ? 4 : -1;
        }
        return -1;
    }

    // Length of the prefix of s that is not a truncated trailing UTF-8 sequence.
    static size_t complete_utf8_len(const std::string& s) {
        size_t i = 0, last = 0;
        const size_t n = s.size();
        while (i < n) {
            int st = utf8_seq_status(s, i);
            if (st < 0) { ++i; last = i; continue; } // invalid byte; sanitize later
            if (st == 0) break;                      // truncated valid prefix; hold
            i += (size_t)st;
            last = i;
        }
        return last;
    }

    // Replace malformed UTF-8 bytes with U+FFFD so SSE JSON stays valid text.
    static std::string sanitize_utf8(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            int st = utf8_seq_status(s, i);
            if (st > 0) { out.append(s, i, (size_t)st); i += (size_t)st; }
            else { out += "\xEF\xBF\xBD"; ++i; }
        }
        return out;
    }

    static size_t partial_tag_hold(const std::string& s, const char* tag) {
        const size_t tl = std::strlen(tag);
        for (size_t k = std::min<size_t>(tl - 1, s.size()); k > 0; --k) {
            if (s.compare(s.size() - k, k, tag, k) == 0) return k;
        }
        return 0;
    }

    template <typename EmitToolFn>
    void drain_complete_tool_calls(EmitToolFn&& emit_tool) {
        while (true) {
            size_t tc = tool_buf.find("[TOOL_CALLS]");
            if (tc == std::string::npos) break;
            size_t cur = tc + 12;
            size_t args_pos = tool_buf.find("[ARGS]", cur);
            if (args_pos == std::string::npos) break;
            size_t arg_end = find_json_value_end(tool_buf, args_pos + 6);
            if (arg_end == std::string::npos) break;
            std::string one = tool_buf.substr(tc, arg_end - tc);
            auto parsed = parse_tekken_tool_calls(one);
            for (const auto& call : parsed) {
                emit_tool(tool_call_index++, call);
            }
            tool_buf.erase(0, arg_end);
        }
    }

    template <typename EmitFn, typename EmitToolFn>
    void feed(const std::string& piece, EmitFn&& emit, EmitToolFn&& emit_tool) {
        pending += piece;
        const size_t complete = complete_utf8_len(pending);
        std::string tail;
        if (complete < pending.size()) {
            tail = pending.substr(complete);
            pending.erase(complete);
        }
        while (!pending.empty()) {
            if (state == S_CONTENT) {
                size_t p_think = pending.find("[THINK]");
                size_t p_tc = pending.find("[TOOL_CALLS]");
                if (p_think != std::string::npos && (p_tc == std::string::npos || p_think < p_tc)) {
                    if (p_think > 0) emit(false, sanitize_utf8(pending.substr(0, p_think)));
                    pending.erase(0, p_think + 7);
                    state = S_THINK;
                    continue;
                }
                if (p_tc != std::string::npos) {
                    if (p_tc > 0) emit(false, sanitize_utf8(pending.substr(0, p_tc)));
                    tool_buf += sanitize_utf8(pending.substr(p_tc));
                    pending.clear();
                    state = S_TOOL_CALLS;
                    drain_complete_tool_calls(emit_tool);
                    break;
                }
                size_t hold = std::max(partial_tag_hold(pending, "[THINK]"),
                                       partial_tag_hold(pending, "[TOOL_CALLS]"));
                if (pending.size() > hold) {
                    emit(false, sanitize_utf8(pending.substr(0, pending.size() - hold)));
                    pending.erase(0, pending.size() - hold);
                }
                break;
            } else if (state == S_THINK) {
                size_t p = pending.find("[/THINK]");
                if (p != std::string::npos) {
                    if (p > 0) emit(true, sanitize_utf8(pending.substr(0, p)));
                    pending.erase(0, p + 8);
                    state = S_CONTENT;
                    continue;
                }
                size_t hold = partial_tag_hold(pending, "[/THINK]");
                if (pending.size() > hold) {
                    emit(true, sanitize_utf8(pending.substr(0, pending.size() - hold)));
                    pending.erase(0, pending.size() - hold);
                }
                break;
            } else {
                tool_buf += sanitize_utf8(pending);
                pending.clear();
                drain_complete_tool_calls(emit_tool);
                break;
            }
        }
        pending += tail;
    }

    template <typename EmitFn, typename EmitToolFn>
    void flush(EmitFn&& emit, EmitToolFn&& emit_tool) {
        if (state == S_TOOL_CALLS) {
            if (!pending.empty()) {
                tool_buf += sanitize_utf8(pending);
                pending.clear();
            }
            auto rem = parse_tekken_tool_calls(tool_buf);
            for (const auto& call : rem) {
                emit_tool(tool_call_index++, call);
            }
            tool_buf.clear();
        } else if (!pending.empty()) {
            emit(state == S_THINK, sanitize_utf8(pending));
            pending.clear();
        }
    }
};

inline int run_http_server(Mistral5Engine& engine,
                           int port,
                           float default_temp,
                           float default_top_p,
                           float default_min_p,
                           int default_top_k,
                           int default_mtp_depth,
                           bool vision_enabled,
                           bool mtp_enabled,
                           int max_ctx,
                           const std::string& webui_dir,
                           const std::string& bind_host = "",
                           float default_mtp_conf = 0.0f) {
    ::signal(SIGPIPE, SIG_IGN);
    if (port <= 0 || port > 65535) {
        std::fprintf(stderr, "[mistral5] invalid port %d (expected 1..65535)\n", port);
        return 1;
    }
    std::string host = bind_host;
    if (host.empty()) {
        const char* env_host = std::getenv("MISTRAL5_HOST");
        host = (env_host && *env_host) ? std::string(env_host) : std::string("127.0.0.1");
    }
    in_addr bind_addr{};
    if (::inet_pton(AF_INET, host.c_str(), &bind_addr) != 1) {
        std::fprintf(stderr, "[mistral5] invalid IPv4 bind address '%s' (use 127.0.0.1 or 0.0.0.0)\n", host.c_str());
        return 1;
    }

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr = bind_addr;
    addr.sin_port = htons((uint16_t)port);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 16) < 0) {
        std::perror("listen");
        ::close(srv);
        return 1;
    }

    std::fprintf(stderr,
        "[mistral5] WebUI & OpenAI API server listening on http://%s:%d "
        "(temp=%.2f top_p=%.2f min_p=%.3f mtp=%s depth=%d vision=%s webui='%s')\n",
        host.c_str(), port, default_temp, default_top_p, default_min_p,
        mtp_enabled ? "on" : "off", default_mtp_depth,
        vision_enabled ? "on" : "off", webui_dir.c_str());
    if (host != "127.0.0.1" && host != "::1") {
        std::fprintf(stderr, "[mistral5] WARNING: server is bound to %s without authentication\n", host.c_str());
    }

    std::mutex eng_mu;
    std::mutex settings_mu;
    std::mutex image_decode_mu;
    StaticFileCache static_file_cache;
    std::string saved_settings = "{}";
    std::atomic<bool> is_generating{false};
    std::atomic<int> active_conns{0};
    constexpr int kMaxConns = 16;
    constexpr size_t kMaxHeader = 64u * 1024u;
    constexpr size_t kMaxBody = 32u * 1024u * 1024u;
    constexpr size_t kMaxJsonNodes = 262144u;

    auto handle_client = [&](int fd) {
        bool fd_closed = false;
        auto close_fd = [&]() {
            if (fd_closed) return;
            fd_closed = true;
            ::close(fd);
            active_conns.fetch_sub(1, std::memory_order_relaxed);
        };
        try {
        timeval rtv{30, 0}, stv{30, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

        std::string req;
        char buf[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        bool too_large = false;
        bool bad_req = false;
        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end == std::string::npos) {
                    if (req.size() > kMaxHeader) { too_large = true; break; }
                    continue;
                }
                if (header_end > kMaxHeader) { too_large = true; break; }
                bool cl_bad = false;
                size_t p = 0;
                while (p < header_end) {
                    size_t eol = req.find("\r\n", p);
                    if (eol == std::string::npos || eol > header_end) eol = header_end;
                    std::string line = req.substr(p, eol - p);
                    p = eol + 2;
                    auto colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    std::string hname = line.substr(0, colon);
                    for (char& c : hname) c = (char)std::tolower((unsigned char)c);
                    std::string hval = line.substr(colon + 1);
                    if (hname == "content-length") {
                        size_t a = hval.find_first_not_of(" \t");
                        size_t b = hval.find_last_not_of(" \t");
                        if (a == std::string::npos) { cl_bad = true; break; }
                        hval = hval.substr(a, b - a + 1);
                        if (hval.find_first_not_of("0123456789") != std::string::npos) { cl_bad = true; break; }
                        errno = 0;
                        char* endp = nullptr;
                        unsigned long long v = std::strtoull(hval.c_str(), &endp, 10);
                        if (errno != 0 || !endp || *endp != '\0') { cl_bad = true; break; }
                        if (v > (unsigned long long)kMaxBody) { too_large = true; break; }
                        content_len = (size_t)v;
                    } else if (hname == "transfer-encoding") {
                        for (char& c : hval) c = (char)std::tolower((unsigned char)c);
                        if (hval.find("chunked") != std::string::npos) { bad_req = true; break; }
                    }
                }
                if (too_large || bad_req) break;
                if (cl_bad) { bad_req = true; break; }
            }
            if (header_end != std::string::npos) {
                const size_t total_need = header_end + 4 + content_len;
                if (req.size() >= total_need) break;
                if (req.size() > total_need + 64u * 1024u) break;
                if (req.size() > kMaxHeader + 4 + kMaxBody) { too_large = true; break; }
            }
        }
        if (too_large) {
            send_http_response(fd, 413, "Payload Too Large", "application/json",
                               "{\"error\":{\"message\":\"request too large\"}}");
            close_fd();
            return;
        }
        if (bad_req) {
            send_http_response(fd, 400, "Bad Request", "application/json",
                               "{\"error\":{\"message\":\"invalid request headers\"}}");
            close_fd();
            return;
        }
        if (header_end == std::string::npos) { close_fd(); return; }
        if (req.size() < header_end + 4 + content_len) {
            send_http_response(fd, 400, "Bad Request", "application/json",
                               "{\"error\":{\"message\":\"truncated request body\"}}");
            close_fd();
            return;
        }

        std::string first_line = req.substr(0, req.find("\r\n"));
        std::istringstream iss(first_line);
        std::string method, raw_path;
        iss >> method >> raw_path;
        if (method.empty() || raw_path.empty()) {
            send_http_response(fd, 400, "Bad Request", "application/json",
                               "{\"error\":{\"message\":\"invalid request line\"}}");
            close_fd();
            return;
        }
        std::string path = raw_path;
        auto qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);
        // JSON-body routes parse directly from the received buffer; every other
        // route can release it before any response/file I/O.
        const bool json_body_route = (method == "POST" &&
            (path == "/v1/chat/completions" || path == "/settings"));
        if (!json_body_route) std::string().swap(req);
        const long long created = (long long)std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());

        if (method == "OPTIONS") {
            send_http_response(fd, 204, "No Content", "text/plain", "");
            close_fd();
            return;
        }
        if (method == "GET" && (path == "/health" || path == "/v1/health")) {
            char jbuf[512];
            std::snprintf(jbuf, sizeof(jbuf),
                "{\"status\":\"ok\",\"model\":\"NemoChonk-95B-A7B (Mistral 5)\","
                "\"images\":%s,\"image_generation\":false,\"ctx\":%d,\"mtp\":%s,\"mtp_depth\":%d}",
                vision_enabled ? "true" : "false", max_ctx,
                mtp_enabled ? "true" : "false", default_mtp_depth);
            send_http_response(fd, 200, "OK", "application/json", jbuf);
            close_fd();
            return;
        }
        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"NemoChonk-95B-A7B (Mistral 5)\","
                               "\"object\":\"model\",\"created\":" + std::to_string(created) +
                               ",\"owned_by\":\"mistral\"}]}";
            send_http_response(fd, 200, "OK", "application/json", resp);
            close_fd();
            return;
        }
        if (method == "GET" && path == "/mcp") {
            send_http_response(fd, 200, "OK", "application/json", "{\"servers\":[],\"tools\":0}");
            close_fd();
            return;
        }
        if (method == "GET" && path == "/settings") {
            std::string out;
            { std::lock_guard<std::mutex> lk(settings_mu); out = saved_settings; }
            send_http_response(fd, 200, "OK", "application/json", out);
            close_fd();
            return;
        }
        if (method == "POST" && path == "/settings") {
            const char* bd = req.data() + header_end + 4;
            const size_t bl = content_len;
            JsonVal sj;
            const bool valid = parse_json_bytes_limited(bd, bl, sj, kMaxJsonNodes) && sj.type == JsonVal::J_OBJ;
            std::string out;
            if (valid) {
                std::lock_guard<std::mutex> lk(settings_mu);
                saved_settings.assign(bd, bl);
                out = saved_settings;
            }
            std::string().swap(req);
            if (!valid) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                                   "{\"error\":{\"message\":\"settings body must be a JSON object\"}}");
                close_fd();
                return;
            }
            send_http_response(fd, 200, "OK", "application/json", out);
            close_fd();
            return;
        }
        if (method == "GET" && path == "/metrics") {
            // Host-only stats: avoid CUDA verify-state readback while generation may be running.
            auto s = engine.stats(false);
            uint64_t tot = s.expert_hits + s.expert_misses;
            double hit = tot ? (100.0 * (double)s.expert_hits / (double)tot) : 0.0;
            double dtps = s.decode_ms > 0 ? (1000.0 * s.decode_tokens / s.decode_ms) : 0.0;
            double ptps = s.prefill_ms > 0 ? (1000.0 * s.prefill_tokens / s.prefill_ms) : 0.0;
            // Issue #148: report the largest per-GPU persistent footprint (accurate for both
            // 1-GPU and 2-GPU layer-split; falls back to legacy sum if stage counters are absent).
            size_t vram_bytes = std::max(s.vram_stage_bytes[0], s.vram_stage_bytes[1]);
            if (vram_bytes == 0) vram_bytes = s.vram_dense_bytes + s.vram_kv_state_bytes + s.vram_expert_cache_bytes;
            double vram_gb = (double)vram_bytes / (1024.0 * 1024.0 * 1024.0);
            const char* st = is_generating.load() ? "generating" : "idle";
            char jbuf[1024];
            std::snprintf(jbuf, sizeof(jbuf),
                "{\"live\":{\"state\":\"%s\",\"model\":\"NemoChonk-95B-A7B (Mistral 5)\","
                "\"tok_s\":%.2f,\"prefill_tok_s\":%.2f,\"ctx\":%d,\"max_ctx\":%d,"
                "\"gpu_mem_used\":%.2f,\"gpu_mem_total\":31.73,\"hit_rate\":%.1f,\"queued\":0},"
                "\"series\":{\"tok_s\":[%.2f,%.2f]},\"requests\":[]}",
                st, dtps, ptps, engine.current_pos(), max_ctx, vram_gb, hit, dtps, dtps);
            send_http_response(fd, 200, "OK", "application/json", jbuf);
            close_fd();
            return;
        }
        if (method == "GET" && path == "/api/stats") {
            auto s = engine.stats(false);
            uint64_t tot = s.expert_hits + s.expert_misses;
            double hit = tot ? (100.0 * (double)s.expert_hits / (double)tot) : 0.0;
            double dtps = s.decode_ms > 0 ? (1000.0 * s.decode_tokens / s.decode_ms) : 0.0;
            double acc = s.mtp_proposed ? (100.0 * (double)s.mtp_accepted / (double)s.mtp_proposed) : 0.0;
            char jbuf[320];
            std::snprintf(jbuf, sizeof(jbuf),
                "{\"decode_tps\":%.2f,\"hit_pct\":%.1f,\"pos\":%d,\"max_ctx\":%d,\"mtp_accept_pct\":%.1f}",
                dtps, hit, engine.current_pos(), max_ctx, acc);
            send_http_response(fd, 200, "OK", "application/json", jbuf);
            close_fd();
            return;
        }
        if (method == "POST" && path == "/api/stop") {
            engine.request_stop();
            send_http_response(fd, 200, "OK", "application/json", "{\"ok\":true}");
            close_fd();
            return;
        }
        if (method == "POST" && path == "/api/rebalance") {
            int swaps = 0;
            {
                std::lock_guard<std::mutex> lk(eng_mu);
                swaps = engine.rebalance_expert_cache();
            }
            send_http_response(fd, 200, "OK", "application/json",
                "{\"swaps\":" + std::to_string(swaps) + "}");
            close_fd();
            return;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            JsonVal j;
            const bool parsed = parse_json_bytes_limited(req.data() + header_end + 4, content_len,
                                                         j, kMaxJsonNodes);
            std::string().swap(req); // release raw request bytes before prompt formatting/generation
            if (!parsed || j.type != JsonVal::J_OBJ) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                    "{\"error\":{\"message\":\"invalid JSON\"}}");
                close_fd();
                return;
            }
            if (j["messages"].type != JsonVal::J_ARR) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                    "{\"error\":{\"message\":\"messages must be an array\"}}");
                close_fd();
                return;
            }
            GenerateParams gp;
            gp.temperature = j.has("temperature") ? j["temperature"].as_float(default_temp) : default_temp;
            gp.top_p = j.has("top_p") ? j["top_p"].as_float(default_top_p) : default_top_p;
            gp.min_p = j.has("min_p") ? j["min_p"].as_float(default_min_p) : default_min_p;
            gp.top_k = j.has("top_k") ? j["top_k"].as_int(default_top_k) : default_top_k;
            gp.max_tokens = j.has("max_completion_tokens") ? j["max_completion_tokens"].as_int(2048)
                          : (j.has("max_tokens") ? j["max_tokens"].as_int(2048) : 2048);
            if (gp.max_tokens <= 0) gp.max_tokens = 2048;
            if (gp.max_tokens > max_ctx) gp.max_tokens = max_ctx;
            if (gp.temperature < 0.0f) gp.temperature = 0.0f;
            if (!(gp.top_p > 0.0f && gp.top_p <= 1.0f)) gp.top_p = 1.0f;
            if (!(gp.min_p >= 0.0f && gp.min_p < 1.0f)) gp.min_p = 0.0f;
            if (gp.top_k < 0) gp.top_k = 0;
            gp.seed = j.has("seed") ? (uint64_t)j["seed"].as_i64(42)
                                    : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
            gp.mtp_depth = default_mtp_depth;
            gp.mtp_conf_threshold = j.has("mtp_conf") ? j["mtp_conf"].as_float(default_mtp_conf) : default_mtp_conf;
            gp.use_mtp = mtp_enabled;
            if (!std::isfinite(gp.temperature)) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                    "{\"error\":{\"message\":\"temperature must be a finite number\"}}");
                close_fd();
                return;
            }
            if (!std::isfinite(gp.mtp_conf_threshold)) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                    "{\"error\":{\"message\":\"mtp_conf must be a finite number\"}}");
                close_fd();
                return;
            }
            bool stream = j.has("stream") ? j["stream"].as_bool(false) : false;
            std::string reasoning_effort = j.has("reasoning_effort") ? j["reasoning_effort"].as_str("low") : "low";
            bool strip_hist_think = j.has("strip_think") ? j["strip_think"].as_bool(true) : true;

            std::string img_uri;
            int img_count = 0;
            const JsonVal* tools_ptr = j.has("tools") ? &j["tools"] : nullptr;
            const JsonVal* tool_choice_ptr = j.has("tool_choice") ? &j["tool_choice"] : nullptr;
            const int tools_count = (tools_ptr && tools_ptr->type == JsonVal::J_ARR) ? (int)tools_ptr->arr.size() : 0;
            std::string prompt = format_mistral_chat_prompt(
                j["messages"], reasoning_effort, strip_hist_think, img_uri, &img_count, tools_ptr, tool_choice_ptr);
            j = JsonVal{};
            if (img_count > 1) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                    "{\"error\":{\"message\":\"only one image per request is supported\"}}");
                close_fd();
                return;
            }
            if (!img_uri.empty() && !vision_enabled) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                    "{\"error\":{\"message\":\"vision is disabled for this server\"}}");
                close_fd();
                return;
            }
            std::string img_bytes;
            bool has_img = false;
            if (!img_uri.empty()) {
                bool decoded = false;
                {
                    // Serialize base64 decode to cap transient peak host RAM.
                    std::lock_guard<std::mutex> ilk(image_decode_mu);
                    decoded = decode_data_uri_image(img_uri, img_bytes);
                }
                std::string().swap(img_uri);
                if (!decoded) {
                    send_http_response(fd, 400, "Bad Request", "application/json",
                        "{\"error\":{\"message\":\"invalid or unsupported image data URI\"}}");
                    close_fd();
                    return;
                }
                has_img = true;
            }
            auto cleanup_img = [&]() { std::string().swap(img_bytes); };
            std::vector<int32_t> prompt_ids = engine.encode(prompt, true);
            std::string().swap(prompt);
            const int prompt_tokens = (int)prompt_ids.size();
            std::fprintf(stderr, "[mistral5] REQ stream=%d prompt_toks=%d max_toks=%d temp=%.2f tools=%d img=%d pos=%d\n",
                         stream ? 1 : 0, prompt_tokens, gp.max_tokens, gp.temperature,
                         tools_count, has_img ? 1 : 0, engine.current_pos());

            std::lock_guard<std::mutex> lk(eng_mu);
            if (has_img) engine.reset();
            engine.clear_stop();
            is_generating.store(true);
            const std::string created_str = std::to_string(created);

            if (stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n";
                bool send_failed = !send_str(fd, hdr);
                bool ok = true;
                int comp_toks = 0;
                std::string err;
                const std::string sse_prefix =
                    "data: {\"id\":\"chatcmpl-m5\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    created_str + ",\"model\":\"NemoChonk-95B-A7B (Mistral 5)\","
                    "\"choices\":[{\"index\":0,\"delta\":{";
                if (!send_failed) {
                    std::string first = sse_prefix +
                        "\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, first)) send_failed = true;
                }
                ThinkStreamSplitter splitter;
                int emitted_tool_calls = 0;
                std::string sse_chunk;
                auto emit_delta = [&](bool is_think, const std::string& text) {
                    if (text.empty() || send_failed) return;
                    const char* field = is_think ? "reasoning_content" : "content";
                    sse_chunk.assign(sse_prefix);
                    sse_chunk += "\"";
                    sse_chunk += field;
                    sse_chunk += "\":\"";
                    json_escape_into(text, sse_chunk);
                    sse_chunk += "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, sse_chunk)) { send_failed = true; engine.request_stop(); }
                };
                auto emit_tool = [&](int idx, const ParsedToolCall& tc) {
                    if (send_failed) return;
                    ++emitted_tool_calls;
                    sse_chunk.assign(sse_prefix);
                    sse_chunk += "\"tool_calls\":[{\"index\":";
                    sse_chunk += std::to_string(idx);
                    sse_chunk += ",\"id\":\"";
                    json_escape_into(tc.id, sse_chunk);
                    sse_chunk += "\",\"type\":\"function\",\"function\":{\"name\":\"";
                    json_escape_into(tc.name, sse_chunk);
                    sse_chunk += "\",\"arguments\":\"";
                    json_escape_into(tc.arguments, sse_chunk);
                    sse_chunk += "\"}}]},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, sse_chunk)) { send_failed = true; engine.request_stop(); }
                };
                auto cb = [&](int32_t, const std::string& piece) {
                    ++comp_toks;
                    if (!send_failed) splitter.feed(piece, emit_delta, emit_tool);
                };
                if (has_img) {
                    ok = engine.generate_with_image_ids(prompt_ids, img_bytes, gp, cb, err);
                } else {
                    ok = engine.generate_ids(prompt_ids, gp, cb, err);
                }
                if (!send_failed) splitter.flush(emit_delta, emit_tool);
                cleanup_img();
                if (!ok) {
                    std::fprintf(stderr, "[mistral5] STREAM_ERR (prompt=%d comp=%d pos=%d): %s\n",
                                 prompt_tokens, comp_toks, engine.current_pos(), err.c_str());
                    if (!send_failed) {
                        std::string ev = "data: {\"error\":{\"message\":\"";
                        json_escape_into(err, ev);
                        ev += "\"}}\n\n";
                        send_str(fd, ev);
                    }
                } else if (!send_failed) {
                    const char* finish = (emitted_tool_calls > 0) ? "tool_calls"
                                       : ((comp_toks >= gp.max_tokens) ? "length" : "stop");
                    const int total_toks = prompt_tokens + comp_toks;
                    std::string fin;
                    fin.reserve(320);
                    fin += "data: {\"id\":\"chatcmpl-m5\",\"object\":\"chat.completion.chunk\",\"created\":";
                    fin += created_str;
                    fin += ",\"model\":\"NemoChonk-95B-A7B (Mistral 5)\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"";
                    fin += finish;
                    fin += "\"}],\"usage\":{\"prompt_tokens\":";
                    fin += std::to_string(prompt_tokens);
                    fin += ",\"completion_tokens\":";
                    fin += std::to_string(comp_toks);
                    fin += ",\"total_tokens\":";
                    fin += std::to_string(total_toks);
                    fin += "}}\n\ndata: [DONE]\n\n";
                    send_str(fd, fin);
                }
            } else {
                std::string err;
                int comp_toks = 0;
                std::string content_out, reasoning_out;
                std::vector<ParsedToolCall> tool_calls;
                ThinkStreamSplitter parser;
                auto on_text = [&](bool is_think, const std::string& t) {
                    if (is_think) reasoning_out += t;
                    else content_out += t;
                };
                auto on_tool = [&](int, const ParsedToolCall& tc) { tool_calls.push_back(tc); };
                // Feed the think/tool parser incrementally instead of buffering the
                // whole completion in an intermediate string and parsing it twice.
                auto on_piece = [&](int32_t, const std::string& p) {
                    ++comp_toks;
                    parser.feed(p, on_text, on_tool);
                };
                bool ok = has_img
                    ? engine.generate_with_image_ids(prompt_ids, img_bytes, gp, on_piece, err)
                    : engine.generate_ids(prompt_ids, gp, on_piece, err);
                cleanup_img();
                if (!ok) {
                    std::fprintf(stderr, "[mistral5] NONSTREAM_ERR (prompt=%d comp=%d pos=%d): %s\n",
                                 prompt_tokens, comp_toks, engine.current_pos(), err.c_str());
                    std::string err_body = "{\"error\":{\"message\":\"";
                    json_escape_into(err, err_body);
                    err_body += "\"}}";
                    send_http_response(fd, 500, "Internal Server Error", "application/json", err_body);
                } else {
                    parser.flush(on_text, on_tool);

                    const char* finish = (!tool_calls.empty()) ? "tool_calls"
                                       : ((comp_toks >= gp.max_tokens) ? "length" : "stop");
                    const int total_toks = prompt_tokens + comp_toks;
                    std::string msg;
                    msg.reserve(64 + content_out.size() + reasoning_out.size());
                    msg += "{\"role\":\"assistant\",\"content\":";
                    if (content_out.empty() && !tool_calls.empty()) {
                        msg += "null";
                    } else {
                        msg += "\"";
                        json_escape_into(content_out, msg);
                        msg += "\"";
                    }
                    if (!reasoning_out.empty()) {
                        msg += ",\"reasoning_content\":\"";
                        json_escape_into(reasoning_out, msg);
                        msg += "\"";
                    }
                    if (!tool_calls.empty()) {
                        msg += ",\"tool_calls\":";
                        format_tool_calls_json_into(tool_calls, msg);
                    }
                    msg += "}";
                    std::string resp;
                    resp.reserve(256 + msg.size());
                    resp += "{\"id\":\"chatcmpl-m5\",\"object\":\"chat.completion\",\"created\":";
                    resp += created_str;
                    resp += ",\"model\":\"NemoChonk-95B-A7B (Mistral 5)\",\"choices\":[{\"index\":0,\"message\":";
                    resp += msg;
                    resp += ",\"finish_reason\":\"";
                    resp += finish;
                    resp += "\"}],\"usage\":{\"prompt_tokens\":";
                    resp += std::to_string(prompt_tokens);
                    resp += ",\"completion_tokens\":";
                    resp += std::to_string(comp_toks);
                    resp += ",\"total_tokens\":";
                    resp += std::to_string(total_toks);
                    resp += "}}";
                    send_http_response(fd, 200, "OK", "application/json", resp);
                }
            }
            is_generating.store(false);
            close_fd();
            return;
        }

        if (method == "GET" && serve_static_file(fd, webui_dir, raw_path, &static_file_cache)) {
            close_fd();
            return;
        }

        send_http_response(fd, 404, "Not Found", "application/json", "{\"error\":{\"message\":\"Not Found\"}}");
        close_fd();
        } catch (const std::bad_alloc&) {
            try {
                send_http_response(fd, 503, "Service Unavailable", "application/json",
                                   "{\"error\":{\"message\":\"out of memory\"}}");
            } catch (...) {}
            close_fd();
        } catch (...) {
            try {
                send_http_response(fd, 500, "Internal Server Error", "application/json",
                                   "{\"error\":{\"message\":\"internal server error\"}}");
            } catch (...) {}
            close_fd();
        }
    };

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        if (active_conns.load(std::memory_order_relaxed) >= kMaxConns) {
            send_http_response(cfd, 503, "Service Unavailable", "application/json",
                               "{\"error\":{\"message\":\"too many connections\"}}");
            ::close(cfd);
            continue;
        }
        active_conns.fetch_add(1, std::memory_order_relaxed);
        try {
            std::thread(handle_client, cfd).detach();
        } catch (...) {
            active_conns.fetch_sub(1, std::memory_order_relaxed);
            ::close(cfd);
        }
    }
    ::close(srv);
    return 0;
}

} // namespace strata::mistral5

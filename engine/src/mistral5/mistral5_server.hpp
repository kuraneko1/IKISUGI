#pragma once

#include "strata/mistral5/engine.hpp"
#include "mistral5_safetensors.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::mistral5 {

inline std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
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
    return o;
}

inline std::string base64_decode_bytes(const std::string& in) {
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
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        int8_t d = T[c];
        if (d == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

inline bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

inline void send_http_response(int fd, int code, const char* status, const char* ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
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

inline bool serve_static_file(int fd, const std::string& webui_dir, const std::string& req_path) {
    if (webui_dir.empty()) return false;
    std::string rel = req_path;
    auto qpos = rel.find('?');
    if (qpos != std::string::npos) rel = rel.substr(0, qpos);
    if (rel == "/" || rel.empty()) rel = "/index.html";
    if (rel.rfind("/web/", 0) == 0) rel = rel.substr(4);
    if (rel.find("..") != std::string::npos) return false;
    std::string full = webui_dir + rel;
    struct stat st{};
    if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    std::ifstream ifs(full, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    send_http_response(fd, 200, "OK", guess_mime_type(full), ss.str());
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

// Extracts text + optional last data:image/...;base64,... image from OpenAI messages array.
inline std::string format_mistral_chat_prompt(const JsonVal& messages,
                                              const std::string& reasoning_effort,
                                              bool strip_hist_think,
                                              std::string& out_image_data_uri) {
    std::string prompt;
    out_image_data_uri.clear();
    if (messages.type != JsonVal::J_ARR) return prompt;

    auto extract_content = [&](const JsonVal& c, bool capture_image) -> std::string {
        if (c.type == JsonVal::J_STR) return c.as_str();
        if (c.type == JsonVal::J_ARR) {
            std::string txt;
            for (const auto& part : c.arr) {
                std::string ptype = part["type"].as_str();
                if (ptype == "text") {
                    if (!txt.empty()) txt += "\n";
                    txt += part["text"].as_str();
                } else if (capture_image && ptype == "image_url") {
                    std::string url = part["image_url"]["url"].as_str();
                    if (!url.empty()) out_image_data_uri = url;
                }
            }
            return txt;
        }
        return "";
    };

    for (const auto& m : messages.arr) {
        std::string role = m["role"].as_str();
        if (role == "system" || role == "developer") {
            prompt += "[SYSTEM_PROMPT]" + extract_content(m["content"], false) + "[/SYSTEM_PROMPT]";
        }
    }
    bool emitted_settings = false;
    for (const auto& m : messages.arr) {
        std::string role = m["role"].as_str();
        if (role == "user") {
            if (!emitted_settings && !reasoning_effort.empty() && reasoning_effort != "off") {
                std::string eff = reasoning_effort;
                if (eff == "true") eff = "low";
                else if (eff == "false") eff = "none";
                prompt += "[MODEL_SETTINGS]{\"reasoning_effort\":\"" + json_escape(eff) + "\"}[/MODEL_SETTINGS]";
                emitted_settings = true;
            }
            std::string content = extract_content(m["content"], true);
            prompt += "[INST]" + content + "[/INST]";
        } else if (role == "assistant") {
            std::string content = extract_content(m["content"], false);
            if (strip_hist_think) content = strip_think_blocks(content);
            prompt += content + "</s>";
        }
    }
    return prompt;
}

inline bool save_data_uri_to_tmp(const std::string& uri, std::string& out_path) {
    static std::atomic<uint64_t> counter{0};
    auto comma = uri.find(',');
    if (uri.rfind("data:", 0) == 0 && comma != std::string::npos) {
        std::string raw = base64_decode_bytes(uri.substr(comma + 1));
        if (raw.empty()) return false;
        out_path = "/tmp/m5_webui_img_" + std::to_string(++counter) + ".img";
        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) return false;
        ofs.write(raw.data(), (std::streamsize)raw.size());
        return ofs.good();
    }
    return false;
}

// Return number of trailing bytes in s[0..n) that form an incomplete multi-byte UTF-8 sequence (0..3).
// Invalid lead/orphan continuation bytes return 0 so they are flushed rather than hanging the stream.
inline size_t utf8_incomplete_tail(const std::string& s, size_t n) {
    if (n == 0) return 0;
    size_t back = 0;
    while (back < n && back < 3 && (static_cast<unsigned char>(s[n - 1 - back]) & 0xC0u) == 0x80u) {
        ++back;
    }
    if (back == n) return 0; // only orphan continuation bytes
    unsigned char lead = static_cast<unsigned char>(s[n - 1 - back]);
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u) expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    else return 0; // invalid lead byte -> do not hold
    size_t have = back + 1;
    return (have < expected) ? have : 0;
}

// Streaming [THINK] ... [/THINK] splitter for OpenAI SSE delta.reasoning_content vs delta.content.
// Also buffers incomplete UTF-8 tail bytes so multi-byte characters (e.g. emoji) are never split across chunks.
struct ThinkStreamSplitter {
    bool in_think = false;
    std::string pending;

    template <typename EmitFn>
    void feed(const std::string& piece, EmitFn&& emit) {
        pending += piece;
        while (!pending.empty()) {
            if (!in_think) {
                size_t p = pending.find("[THINK]");
                if (p != std::string::npos) {
                    if (p > 0) emit(false, pending.substr(0, p));
                    pending.erase(0, p + 7);
                    in_think = true;
                    continue;
                }
                // Hold potential partial prefix of "[THINK]"
                size_t hold = 0;
                const char* tag = "[THINK]";
                for (size_t k = std::min<size_t>(6, pending.size()); k > 0; --k) {
                    if (pending.compare(pending.size() - k, k, tag, k) == 0) { hold = k; break; }
                }
                size_t emit_len = pending.size() - hold;
                if (hold == 0) emit_len -= utf8_incomplete_tail(pending, emit_len);
                if (emit_len > 0) {
                    emit(false, pending.substr(0, emit_len));
                    pending.erase(0, emit_len);
                }
                break;
            } else {
                size_t p = pending.find("[/THINK]");
                if (p != std::string::npos) {
                    if (p > 0) emit(true, pending.substr(0, p));
                    pending.erase(0, p + 8);
                    in_think = false;
                    continue;
                }
                size_t hold = 0;
                const char* tag = "[/THINK]";
                for (size_t k = std::min<size_t>(7, pending.size()); k > 0; --k) {
                    if (pending.compare(pending.size() - k, k, tag, k) == 0) { hold = k; break; }
                }
                size_t emit_len = pending.size() - hold;
                if (hold == 0) emit_len -= utf8_incomplete_tail(pending, emit_len);
                if (emit_len > 0) {
                    emit(true, pending.substr(0, emit_len));
                    pending.erase(0, emit_len);
                }
                break;
            }
        }
    }

    template <typename EmitFn>
    void flush(EmitFn&& emit) {
        if (!pending.empty()) {
            emit(in_think, pending);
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
                           float default_mtp_conf = 0.0f) {
    ::signal(SIGPIPE, SIG_IGN);

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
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
        "[mistral5] WebUI & OpenAI API server listening on http://0.0.0.0:%d "
        "(temp=%.2f top_p=%.2f min_p=%.3f mtp=%s depth=%d vision=%s webui='%s')\n",
        port, default_temp, default_top_p, default_min_p,
        mtp_enabled ? "on" : "off", default_mtp_depth,
        vision_enabled ? "on" : "off", webui_dir.c_str());

    std::mutex eng_mu;
    std::mutex settings_mu;
    std::string saved_settings = "{}";
    std::atomic<bool> is_generating{false};

    auto handle_client = [&](int fd) {
        std::string req;
        char buf[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdr = req.substr(0, header_end);
                    for (char& c : hdr) c = (char)std::tolower((unsigned char)c);
                    auto pos = hdr.find("content-length:");
                    if (pos != std::string::npos) {
                        content_len = (size_t)std::strtoull(hdr.c_str() + pos + 15, nullptr, 10);
                    }
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
            if (req.size() > (32u << 20)) break; // allow up to 32 MB for base64 images
        }
        if (header_end == std::string::npos) { ::close(fd); return; }

        std::string first_line = req.substr(0, req.find("\r\n"));
        std::istringstream iss(first_line);
        std::string method, raw_path;
        iss >> method >> raw_path;
        std::string path = raw_path;
        auto qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);
        std::string body = req.substr(header_end + 4, std::min(content_len, req.size() - (header_end + 4)));

        if (method == "OPTIONS") {
            send_http_response(fd, 204, "No Content", "text/plain", "");
            ::close(fd);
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
            ::close(fd);
            return;
        }
        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            send_http_response(fd, 200, "OK", "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":\"NemoChonk-95B-A7B (Mistral 5)\",\"object\":\"model\"}]}");
            ::close(fd);
            return;
        }
        if (method == "GET" && path == "/mcp") {
            send_http_response(fd, 200, "OK", "application/json", "{\"servers\":[],\"tools\":0}");
            ::close(fd);
            return;
        }
        if (method == "GET" && path == "/settings") {
            std::lock_guard<std::mutex> lk(settings_mu);
            send_http_response(fd, 200, "OK", "application/json", saved_settings);
            ::close(fd);
            return;
        }
        if (method == "POST" && path == "/settings") {
            std::lock_guard<std::mutex> lk(settings_mu);
            if (!body.empty()) saved_settings = body;
            send_http_response(fd, 200, "OK", "application/json", saved_settings);
            ::close(fd);
            return;
        }
        if (method == "GET" && path == "/metrics") {
            auto s = engine.stats();
            uint64_t tot = s.expert_hits + s.expert_misses;
            double hit = tot ? (100.0 * (double)s.expert_hits / (double)tot) : 0.0;
            double dtps = s.decode_ms > 0 ? (1000.0 * s.decode_tokens / s.decode_ms) : 0.0;
            double ptps = s.prefill_ms > 0 ? (1000.0 * s.prefill_tokens / s.prefill_ms) : 0.0;
            double vram_gb = (double)(s.vram_dense_bytes + s.vram_kv_state_bytes + s.vram_expert_cache_bytes) / (1024.0 * 1024.0 * 1024.0);
            const char* st = is_generating.load() ? "generating" : "idle";
            char jbuf[1024];
            std::snprintf(jbuf, sizeof(jbuf),
                "{\"live\":{\"state\":\"%s\",\"model\":\"NemoChonk-95B-A7B (Mistral 5)\","
                "\"tok_s\":%.2f,\"prefill_tok_s\":%.2f,\"ctx\":%d,\"max_ctx\":%d,"
                "\"gpu_mem_used\":%.2f,\"gpu_mem_total\":31.73,\"hit_rate\":%.1f,\"queued\":0},"
                "\"series\":{\"tok_s\":[%.2f,%.2f]},\"requests\":[]}",
                st, dtps, ptps, engine.current_pos(), max_ctx, vram_gb, hit, dtps, dtps);
            send_http_response(fd, 200, "OK", "application/json", jbuf);
            ::close(fd);
            return;
        }
        if (method == "GET" && path == "/api/stats") {
            auto s = engine.stats();
            uint64_t tot = s.expert_hits + s.expert_misses;
            double hit = tot ? (100.0 * (double)s.expert_hits / (double)tot) : 0.0;
            double dtps = s.decode_ms > 0 ? (1000.0 * s.decode_tokens / s.decode_ms) : 0.0;
            double acc = s.mtp_proposed ? (100.0 * (double)s.mtp_accepted / (double)s.mtp_proposed) : 0.0;
            char jbuf[320];
            std::snprintf(jbuf, sizeof(jbuf),
                "{\"decode_tps\":%.2f,\"hit_pct\":%.1f,\"pos\":%d,\"max_ctx\":%d,\"mtp_accept_pct\":%.1f}",
                dtps, hit, engine.current_pos(), max_ctx, acc);
            send_http_response(fd, 200, "OK", "application/json", jbuf);
            ::close(fd);
            return;
        }
        if (method == "POST" && path == "/api/stop") {
            engine.request_stop();
            send_http_response(fd, 200, "OK", "application/json", "{\"ok\":true}");
            ::close(fd);
            return;
        }
        if (method == "POST" && path == "/api/rebalance") {
            std::lock_guard<std::mutex> lk(eng_mu);
            int swaps = engine.rebalance_expert_cache();
            send_http_response(fd, 200, "OK", "application/json",
                "{\"swaps\":" + std::to_string(swaps) + "}");
            ::close(fd);
            return;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            JsonVal j;
            if (!parse_json_string(body, j)) {
                send_http_response(fd, 400, "Bad Request", "application/json",
                    "{\"error\":{\"message\":\"invalid JSON\"}}");
                ::close(fd);
                return;
            }
            GenerateParams gp;
            gp.temperature = j.has("temperature") ? j["temperature"].as_float(default_temp) : default_temp;
            gp.top_p = j.has("top_p") ? j["top_p"].as_float(default_top_p) : default_top_p;
            gp.min_p = j.has("min_p") ? j["min_p"].as_float(default_min_p) : default_min_p;
            gp.top_k = j.has("top_k") ? j["top_k"].as_int(default_top_k) : default_top_k;
            gp.max_tokens = j.has("max_tokens") ? j["max_tokens"].as_int(2048) : 2048;
            if (gp.max_tokens <= 0) gp.max_tokens = 2048;
            gp.seed = j.has("seed") ? (uint64_t)j["seed"].as_int(42)
                                    : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
            gp.mtp_depth = default_mtp_depth;
            gp.mtp_conf_threshold = j.has("mtp_conf") ? j["mtp_conf"].as_float(default_mtp_conf) : default_mtp_conf;
            gp.use_mtp = mtp_enabled;
            bool stream = j.has("stream") ? j["stream"].as_bool(false) : false;
            std::string reasoning_effort = j.has("reasoning_effort") ? j["reasoning_effort"].as_str("low") : "low";
            bool strip_hist_think = j.has("strip_think") ? j["strip_think"].as_bool(true) : true;

            std::string img_uri;
            std::string prompt = format_mistral_chat_prompt(j["messages"], reasoning_effort, strip_hist_think, img_uri);
            std::string img_tmp_path;
            bool has_img = !img_uri.empty() && vision_enabled && save_data_uri_to_tmp(img_uri, img_tmp_path);

            std::lock_guard<std::mutex> lk(eng_mu);
            if (has_img) engine.reset();
            engine.clear_stop();
            is_generating.store(true);

            if (stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                send_str(fd, hdr);

                ThinkStreamSplitter splitter;
                int comp_toks = 0;
                auto emit_delta = [&](bool is_think, const std::string& text) {
                    if (text.empty()) return;
                    std::string field = is_think ? "reasoning_content" : "content";
                    std::string chunk =
                        "data: {\"id\":\"chatcmpl-m5\",\"object\":\"chat.completion.chunk\","
                        "\"model\":\"NemoChonk-95B-A7B (Mistral 5)\",\"choices\":[{\"index\":0,\"delta\":{\"" +
                        field + "\":\"" + json_escape(text) + "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, chunk)) engine.request_stop();
                };

                std::string err;
                auto cb = [&](int32_t, const std::string& piece) {
                    ++comp_toks;
                    splitter.feed(piece, emit_delta);
                };
                if (has_img) {
                    engine.generate_with_image(prompt, img_tmp_path, gp, cb, err);
                } else {
                    engine.generate(prompt, gp, cb, err);
                }
                splitter.flush(emit_delta);
                if (!img_tmp_path.empty()) ::unlink(img_tmp_path.c_str());

                std::string fin =
                    "data: {\"id\":\"chatcmpl-m5\",\"object\":\"chat.completion.chunk\","
                    "\"model\":\"NemoChonk-95B-A7B (Mistral 5)\",\"choices\":[{\"index\":0,\"delta\":{},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":" +
                    std::to_string(comp_toks) + "}}\n\ndata: [DONE]\n\n";
                send_str(fd, fin);
            } else {
                std::string acc, err;
                bool ok = has_img
                    ? engine.generate_with_image(prompt, img_tmp_path, gp, [&](int32_t, const std::string& p) { acc += p; }, err)
                    : engine.generate(prompt, gp, [&](int32_t, const std::string& p) { acc += p; }, err);
                if (!img_tmp_path.empty()) ::unlink(img_tmp_path.c_str());
                if (!ok) {
                    send_http_response(fd, 500, "Internal Server Error", "application/json",
                        "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                } else {
                    std::string resp =
                        "{\"id\":\"chatcmpl-m5\",\"object\":\"chat.completion\","
                        "\"model\":\"NemoChonk-95B-A7B (Mistral 5)\","
                        "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                        json_escape(acc) + "\"},\"finish_reason\":\"stop\"}]}";
                    send_http_response(fd, 200, "OK", "application/json", resp);
                }
            }
            is_generating.store(false);
            ::close(fd);
            return;
        }

        if (method == "GET" && serve_static_file(fd, webui_dir, raw_path)) {
            ::close(fd);
            return;
        }

        send_http_response(fd, 404, "Not Found", "application/json", "{\"error\":{\"message\":\"Not Found\"}}");
        ::close(fd);
    };

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        std::thread(handle_client, cfd).detach();
    }
    ::close(srv);
    return 0;
}

} // namespace strata::mistral5

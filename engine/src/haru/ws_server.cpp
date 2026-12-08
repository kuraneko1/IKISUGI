// src/haru/ws_server.cpp - Zero-dependency POSIX HTTP + RFC 6455 WebSocket server for strata-haru.
#include "strata/haru/ws_server.hpp"

#include "json_min.hpp"
#include "webui_html.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace strata::haru {

namespace {

// Minimal self-contained SHA-1 for RFC 6455 WebSocket Sec-WebSocket-Accept
void sha1(const uint8_t* data, size_t len, uint8_t out[20]) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu, h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    std::vector<uint8_t> msg(data, data + len);
    msg.push_back(0x80);
    while ((msg.size() % 64) != 56) msg.push_back(0);
    uint64_t bit_len = static_cast<uint64_t>(len) * 8;
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF));

    auto rol = [](uint32_t v, int b) { return (v << b) | (v >> (32 - b)); };
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(msg[off + i * 4]) << 24) | (uint32_t(msg[off + i * 4 + 1]) << 16) |
                   (uint32_t(msg[off + i * 4 + 2]) << 8) | uint32_t(msg[off + i * 4 + 3]);
        }
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
            uint32_t temp = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = temp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((hs[i] >> 24) & 0xFF);
        out[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFF);
        out[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFF);
        out[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFF);
    }
}

std::string base64_encode(const uint8_t* data, size_t len) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = uint32_t(data[i]) << 16;
        if (i + 1 < len) v |= uint32_t(data[i + 1]) << 8;
        if (i + 2 < len) v |= uint32_t(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? kTab[v & 63] : '=');
    }
    return out;
}

bool send_all(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (len > 0) {
        ssize_t w = ::send(fd, p, len, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        p += w;
        len -= static_cast<size_t>(w);
    }
    return true;
}

bool recv_exact(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t r = ::recv(fd, p, len, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += r;
        len -= static_cast<size_t>(r);
    }
    return true;
}

bool ws_send_frame(int fd, uint8_t opcode, const void* payload, size_t len) {
    uint8_t hdr[10];
    size_t hlen = 0;
    hdr[hlen++] = 0x80u | (opcode & 0x0Fu);
    if (len < 126) {
        hdr[hlen++] = static_cast<uint8_t>(len);
    } else if (len < 65536) {
        hdr[hlen++] = 126;
        hdr[hlen++] = static_cast<uint8_t>((len >> 8) & 0xFF);
        hdr[hlen++] = static_cast<uint8_t>(len & 0xFF);
    } else {
        hdr[hlen++] = 127;
        for (int i = 7; i >= 0; --i) hdr[hlen++] = static_cast<uint8_t>((len >> (i * 8)) & 0xFF);
    }
    return send_all(fd, hdr, hlen) && (len == 0 || send_all(fd, payload, len));
}

bool ws_recv_frame(int fd, uint8_t& opcode, std::vector<uint8_t>& payload) {
    uint8_t h2[2];
    if (!recv_exact(fd, h2, 2)) return false;
    opcode = h2[0] & 0x0Fu;
    const bool masked = (h2[1] & 0x80u) != 0;
    uint64_t len = h2[1] & 0x7Fu;
    if (len == 126) {
        uint8_t b[2];
        if (!recv_exact(fd, b, 2)) return false;
        len = (uint64_t(b[0]) << 8) | b[1];
    } else if (len == 127) {
        uint8_t b[8];
        if (!recv_exact(fd, b, 8)) return false;
        len = 0;
        for (int i = 0; i < 8; ++i) len = (len << 8) | b[i];
    }
    if (len > 32 * 1024 * 1024) return false;
    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked && !recv_exact(fd, mask, 4)) return false;
    payload.resize(static_cast<size_t>(len));
    if (len > 0 && !recv_exact(fd, payload.data(), static_cast<size_t>(len))) return false;
    if (masked) {
        for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= mask[i & 3];
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) continue;
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

void send_http(int fd, int status, const char* status_text, const char* ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    send_all(fd, hdr.data(), hdr.size());
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

bool send_frame_to_client(int fd, const FrameResult& fr, StreamDetokenizer& detok) {
    // 1) Binary audio frame: [0x01][3200 x float32]
    std::vector<uint8_t> pkt(1 + fr.audio.size() * sizeof(float));
    pkt[0] = 0x01;
    std::memcpy(pkt.data() + 1, fr.audio.data(), fr.audio.size() * sizeof(float));
    if (!ws_send_frame(fd, 0x2, pkt.data(), pkt.size())) return false;

    // 2) JSON text + latency telemetry
    std::string piece = detok.push(fr.token);
    char num_buf[256];
    std::snprintf(num_buf, sizeof(num_buf),
                  "{\"type\":\"text\",\"index\":%d,\"token\":%d,\"total_ms\":%.2f,\"enc_ms\":%.2f,"
                  "\"lm_ms\":%.2f,\"post_ms\":%.2f,\"dec_ms\":%.2f,\"text\":\"",
                  fr.index, fr.token, fr.total_ms, fr.enc_ms, fr.lm_ms, fr.post_ms, fr.dec_ms);
    std::string j = std::string(num_buf) + json_escape(piece) + "\"}";
    return ws_send_frame(fd, 0x1, j.data(), j.size());
}

}  // namespace

bool run_ws_server(HaruEngine& engine, const BpeTokenizer& tokenizer, const ServerConfig& scfg, std::string& err) {
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        err = "socket() failed";
        return false;
    }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(scfg.port));
    addr.sin_addr.s_addr = (scfg.host == "0.0.0.0" || scfg.host.empty())
                               ? INADDR_ANY
                               : inet_addr(scfg.host.c_str());

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(srv);
        err = "bind() failed on port " + std::to_string(scfg.port);
        return false;
    }
    if (::listen(srv, 8) < 0) {
        ::close(srv);
        err = "listen() failed";
        return false;
    }

    std::fprintf(stderr, "[strata-haru] WebUI + WebSocket server listening on http://%s:%d\n",
                 scfg.host.c_str(), scfg.port);

    std::vector<float> uploaded_ref;

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        // Read HTTP headers
        std::string req;
        char chunk[4096];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < 65536) {
            ssize_t r = ::recv(cfd, chunk, sizeof(chunk), 0);
            if (r <= 0) break;
            req.append(chunk, static_cast<size_t>(r));
            hdr_end = req.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) {
            ::close(cfd);
            continue;
        }

        std::string header_part = req.substr(0, hdr_end);
        std::string body_part = req.substr(hdr_end + 4);

        // Parse request line
        size_t sp1 = header_part.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? header_part.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) {
            ::close(cfd);
            continue;
        }
        std::string method = header_part.substr(0, sp1);
        std::string path = header_part.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);

        auto find_hdr = [&](const std::string& name) -> std::string {
            std::string lower_name = name;
            std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), ::tolower);
            std::istringstream iss(header_part);
            std::string line;
            std::getline(iss, line);
            while (std::getline(iss, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                size_t col = line.find(':');
                if (col == std::string::npos) continue;
                std::string k = line.substr(0, col);
                std::transform(k.begin(), k.end(), k.begin(), ::tolower);
                if (k == lower_name) {
                    size_t v0 = col + 1;
                    while (v0 < line.size() && line[v0] == ' ') ++v0;
                    return line.substr(v0);
                }
            }
            return {};
        };

        if (method == "GET" && path == "/") {
            send_http(cfd, 200, "OK", "text/html; charset=utf-8", kWebUiHtml);
            ::close(cfd);
            continue;
        }
        if (method == "GET" && path == "/api/status") {
            char jbuf[256];
            std::snprintf(jbuf, sizeof(jbuf),
                          "{\"ready\":true,\"device\":%d,\"peer\":%d,\"sample_rate\":%d,\"frame_samples\":%d}",
                          engine.topology().main_device, engine.topology().peer_device, engine.config().sample_rate,
                          engine.config().frame_samples);
            send_http(cfd, 200, "OK", "application/json", jbuf);
            ::close(cfd);
            continue;
        }
        if (method == "POST" && path == "/api/reference") {
            size_t content_len = std::strtoull(find_hdr("Content-Length").c_str(), nullptr, 10);
            if (content_len > 32 * 1024 * 1024) {
                send_http(cfd, 413, "Payload Too Large", "text/plain", "reference too large");
                ::close(cfd);
                continue;
            }
            while (body_part.size() < content_len) {
                ssize_t r = ::recv(cfd, chunk, sizeof(chunk), 0);
                if (r <= 0) break;
                body_part.append(chunk, static_cast<size_t>(r));
            }
            if (body_part.size() < content_len) {
                send_http(cfd, 400, "Bad Request", "text/plain", "incomplete reference body");
                ::close(cfd);
                continue;
            }
            const size_t n_floats = std::min(body_part.size(), content_len) / sizeof(float);
            uploaded_ref.resize(n_floats);
            if (n_floats > 0) std::memcpy(uploaded_ref.data(), body_part.data(), n_floats * sizeof(float));
            std::fprintf(stderr, "[strata-haru] Uploaded reference audio: %.2f s (%zu samples)\n",
                         (double)n_floats / engine.config().sample_rate, n_floats);
            send_http(cfd, 200, "OK", "application/json", "{\"ok\":true}");
            ::close(cfd);
            continue;
        }
        if (method == "GET" && path == "/api/chat") {
            std::string ws_key = find_hdr("Sec-WebSocket-Key");
            if (ws_key.empty()) {
                send_http(cfd, 400, "Bad Request", "text/plain", "missing Sec-WebSocket-Key");
                ::close(cfd);
                continue;
            }
            std::string accept_src = ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
            uint8_t digest[20];
            sha1(reinterpret_cast<const uint8_t*>(accept_src.data()), accept_src.size(), digest);
            std::string accept_val = base64_encode(digest, 20);

            std::string upgrade =
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Accept: " + accept_val + "\r\n\r\n";
            if (!send_all(cfd, upgrade.data(), upgrade.size())) {
                ::close(cfd);
                continue;
            }

            std::fprintf(stderr, "[strata-haru] WebSocket call connected\n");
            StreamDetokenizer detok(tokenizer, engine.config().pad_token_id, engine.config().eop_token_id,
                                    engine.config().lm.eos_token_id);
            bool started = false;
            const size_t frame_bytes = static_cast<size_t>(engine.config().frame_samples) * sizeof(float);

            while (true) {
                uint8_t op = 0;
                std::vector<uint8_t> payload;
                if (!ws_recv_frame(cfd, op, payload)) break;
                if (op == 0x8) break;  // close
                if (op == 0x9) { ws_send_frame(cfd, 0xA, payload.data(), payload.size()); continue; }  // pong

                if (op == 0x1) {  // JSON control message
                    std::string txt(payload.begin(), payload.end());
                    detail::JsonVal jv;
                    std::string jerr;
                    detail::JsonParser jp(txt);
                    if (jp.parse(jv, jerr) && jv.type == detail::JsonVal::Object) {
                        auto* t = jv.get("type");
                        if (t && t->as_str() == "start") {
                            std::string sys_p = jv.get("system_prompt") ? jv.get("system_prompt")->as_str() : "";
                            bool speak_first = jv.get("speak_first") ? jv.get("speak_first")->as_bool(true) : true;
                            float guidance = jv.get("guidance_scale") ? static_cast<float>(jv.get("guidance_scale")->as_double(1.5)) : 1.5f;
                            SampleConfig sc;
                            if (auto* v = jv.get("temperature")) sc.temperature = static_cast<float>(v->as_double(0.7));
                            if (auto* v = jv.get("top_k")) sc.top_k = static_cast<int>(v->as_double(25));
                            if (auto* v = jv.get("top_p")) sc.top_p = static_cast<float>(v->as_double(1.0));
                            if (auto* v = jv.get("eop_bias")) sc.eop_bias = static_cast<float>(v->as_double(0.0));
                            bool has_seed = false;
                            uint64_t seed = 0;
                            if (auto* v = jv.get("seed")) {
                                if (v->type == detail::JsonVal::Number) {
                                    has_seed = true;
                                    seed = static_cast<uint64_t>(std::max(0.0, v->as_double(0.0)));
                                }
                            }
                            std::vector<int> prompt_ids = tokenizer.encode_system_prompt(sys_p);
                            detok.reset();
                            FrameResult f0;
                            std::string serr;
                            if (!engine.start(prompt_ids, uploaded_ref.empty() ? nullptr : uploaded_ref.data(),
                                              static_cast<int>(uploaded_ref.size()), speak_first, seed, guidance, sc,
                                              f0, serr, has_seed)) {
                                std::string em = "{\"type\":\"error\",\"error\":\"" + json_escape(serr) + "\"}";
                                ws_send_frame(cfd, 0x1, em.data(), em.size());
                                break;
                            }
                            uint8_t hs = 0x00;
                            ws_send_frame(cfd, 0x2, &hs, 1);
                            if (!send_frame_to_client(cfd, f0, detok)) break;
                            started = true;
                        }
                    }
                } else if (op == 0x2 && started && payload.size() == 1 + frame_bytes && payload[0] == 0x01) {
                    const auto* pcm = reinterpret_cast<const float*>(payload.data() + 1);
                    FrameResult fr;
                    std::string serr;
                    if (!engine.step(pcm, fr, serr)) {
                        std::string em = "{\"type\":\"error\",\"error\":\"" + json_escape(serr) + "\"}";
                        ws_send_frame(cfd, 0x1, em.data(), em.size());
                        break;
                    }
                    if (!send_frame_to_client(cfd, fr, detok)) break;
                }
            }
            std::fprintf(stderr, "[strata-haru] WebSocket call closed\n");
            ::close(cfd);
            continue;
        }

        send_http(cfd, 404, "Not Found", "text/plain", "not found");
        ::close(cfd);
    }

    ::close(srv);
    return true;
}

}  // namespace strata::haru

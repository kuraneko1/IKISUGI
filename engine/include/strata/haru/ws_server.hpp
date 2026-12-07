// include/strata/haru/ws_server.hpp - Zero-dependency POSIX HTTP + RFC 6455 WebSocket server for strata-haru.
#pragma once

#include "strata/haru/bpe_tokenizer.hpp"
#include "strata/haru/haru_engine.hpp"

#include <string>

namespace strata::haru {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 8998;
};

/// Run blocking single-binary HTTP + WebSocket full-duplex speech server (zero Python/PyTorch).
bool run_ws_server(HaruEngine& engine, const BpeTokenizer& tokenizer, const ServerConfig& scfg, std::string& err);

}  // namespace strata::haru

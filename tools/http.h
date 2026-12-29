// armlfm3.cpp - minimal HTTP/1.1 server (POSIX sockets + pthreads, no deps)
// SPDX-License-Identifier: MIT
#pragma once

#include "../src/common.h"
#include <functional>
#include <map>

namespace af3 {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query_string;
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;

    std::string header(const std::string & name, const std::string & def = "") const;
    std::string query(const std::string & key, const std::string & def = "") const;
};

class HttpResponder {
public:
    // complete response with Content-Length
    void send(int status, const std::string & content_type, const std::string & body);
    // chunked response (SSE streaming)
    void begin_stream(int status, const std::string & content_type);
    void write_chunk(const std::string & data);
    void end_stream();
    bool client_closed() const { return closed_; }

    // internal state (used by the connection handler)
    int fd_ = -1;
    bool keep_alive_ = true;
    bool headers_sent_ = false;
    bool chunked_ = false;
    bool finished_ = false;
    bool closed_ = false;

    void write_all(const void * data, size_t n);
};

class HttpServer {
public:
    using Handler = std::function<void(const HttpRequest &, HttpResponder &)>;

    // blocking accept loop; returns on fatal error
    void run(const std::string & host, int port, Handler handler);

    static const char * status_text(int status);
};

std::string url_decode(const std::string & s);

} // namespace af3

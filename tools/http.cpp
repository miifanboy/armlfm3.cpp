// armlfm3.cpp - minimal HTTP/1.1 server
// SPDX-License-Identifier: MIT
#include "http.h"

#include <sys/socket.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <thread>
#include <cctype>

namespace af3 {

std::string url_decode(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '+') out.push_back(' ');
        else if (c == '%' && i + 2 < s.size()) {
            auto hex = [](char h) -> int {
                if (h >= '0' && h <= '9') return h - '0';
                if (h >= 'a' && h <= 'f') return h - 'a' + 10;
                if (h >= 'A' && h <= 'F') return h - 'A' + 10;
                return -1;
            };
            int a = hex(s[i + 1]), b = hex(s[i + 2]);
            if (a >= 0 && b >= 0) {
                out.push_back((char)((a << 4) | b));
                i += 2;
            } else out.push_back(c);
        } else out.push_back(c);
    }
    return out;
}

std::string HttpRequest::header(const std::string & name, const std::string & def) const {
    std::string lname = name;
    for (auto & c : lname) c = (char)std::tolower((unsigned char)c);
    for (const auto & kv : headers) {
        if (kv.first == lname) return kv.second;
    }
    return def;
}

std::string HttpRequest::query(const std::string & key, const std::string & def) const {
    if (query_string.empty()) return def;
    size_t i = 0;
    while (i < query_string.size()) {
        size_t amp = query_string.find('&', i);
        if (amp == std::string::npos) amp = query_string.size();
        std::string part = query_string.substr(i, amp - i);
        size_t eq = part.find('=');
        std::string k = url_decode(eq == std::string::npos ? part : part.substr(0, eq));
        std::string v = eq == std::string::npos ? "" : url_decode(part.substr(eq + 1));
        if (k == key) return v;
        i = amp + 1;
    }
    return def;
}

const char * HttpServer::status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

void HttpResponder::write_all(const void * data, size_t n) {
    const char * p = (const char *)data;
    size_t off = 0;
    while (off < n) {
        ssize_t w = ::send(fd_, p + off, n - off, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            closed_ = true;
            return;
        }
        off += (size_t)w;
    }
}

void HttpResponder::send(int status, const std::string & content_type, const std::string & body) {
    if (finished_) return;
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + HttpServer::status_text(status) + "\r\n";
    hdr += "Content-Type: " + content_type + "\r\n";
    hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    hdr += "Connection: " + std::string(keep_alive_ ? "keep-alive" : "close") + "\r\n";
    hdr += "Access-Control-Allow-Origin: *\r\n";
    hdr += "\r\n";
    write_all(hdr.data(), hdr.size());
    write_all(body.data(), body.size());
    finished_ = true;
}

void HttpResponder::begin_stream(int status, const std::string & content_type) {
    if (headers_sent_) return;
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + HttpServer::status_text(status) + "\r\n";
    hdr += "Content-Type: " + content_type + "\r\n";
    hdr += "Cache-Control: no-cache\r\n";
    hdr += "Transfer-Encoding: chunked\r\n";
    hdr += "Connection: " + std::string(keep_alive_ ? "keep-alive" : "close") + "\r\n";
    hdr += "Access-Control-Allow-Origin: *\r\n";
    hdr += "\r\n";
    write_all(hdr.data(), hdr.size());
    headers_sent_ = true;
    chunked_ = true;
}

void HttpResponder::write_chunk(const std::string & data) {
    if (closed_ || finished_ || data.empty()) return;
    char lenbuf[32];
    int n = snprintf(lenbuf, sizeof(lenbuf), "%zx\r\n", data.size());
    write_all(lenbuf, (size_t)n);
    write_all(data.data(), data.size());
    write_all("\r\n", 2);
}

void HttpResponder::end_stream() {
    if (finished_) return;
    if (chunked_ && !closed_) write_all("0\r\n\r\n", 5);
    finished_ = true;
}

static void handle_connection(int fd, const HttpServer::Handler * handler, const std::string & host_hdr) {
    (void)host_hdr;
    struct timeval tv;
    tv.tv_sec = 300;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    std::string buf;
    char tmp[8192];
    while (true) {
        // read headers
        size_t hdr_end = std::string::npos;
        while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > 128 * 1024) { ::close(fd); return; }
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) { ::close(fd); return; }
            buf.append(tmp, (size_t)r);
        }
        HttpRequest req;
        size_t line_end = buf.find("\r\n");
        std::string reqline = buf.substr(0, line_end);
        {
            size_t sp1 = reqline.find(' ');
            size_t sp2 = reqline.rfind(' ');
            if (sp1 == std::string::npos || sp2 == std::string::npos || sp2 <= sp1) { ::close(fd); return; }
            req.method = reqline.substr(0, sp1);
            std::string target = reqline.substr(sp1 + 1, sp2 - sp1 - 1);
            size_t q = target.find('?');
            if (q == std::string::npos) req.path = url_decode(target);
            else {
                req.path = url_decode(target.substr(0, q));
                req.query_string = target.substr(q + 1);
            }
        }
        size_t pos = line_end + 2;
        while (pos < hdr_end) {
            size_t eol = buf.find("\r\n", pos);
            if (eol == std::string::npos || eol > hdr_end) break;
            std::string line = buf.substr(pos, eol - pos);
            size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string name = line.substr(0, colon);
                for (auto & c : name) c = (char)std::tolower((unsigned char)c);
                std::string val = line.substr(colon + 1);
                while (!val.empty() && (val[0] == ' ' || val[0] == '\t')) val.erase(val.begin());
                req.headers.emplace_back(name, val);
            }
            pos = eol + 2;
        }
        size_t content_len = 0;
        {
            std::string cl = req.header("content-length");
            if (!cl.empty()) content_len = (size_t)strtoull(cl.c_str(), nullptr, 10);
        }
        if (content_len > 64 * 1024 * 1024) { ::close(fd); return; }
        // read body
        while (buf.size() < hdr_end + 4 + content_len) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) { ::close(fd); return; }
            buf.append(tmp, (size_t)r);
        }
        req.body = buf.substr(hdr_end + 4, content_len);
        buf.erase(0, hdr_end + 4 + content_len);

        std::string conn = req.header("connection");
        std::string version = reqline.substr(reqline.rfind(' ') + 1);
        bool keep_alive = version == "HTTP/1.1";
        if (conn == "close" || conn == "Close") keep_alive = false;
        else if (conn == "keep-alive" || conn == "Keep-Alive") keep_alive = true;

        HttpResponder resp;
        resp.fd_ = fd;
        resp.keep_alive_ = keep_alive;
        try {
            (*handler)(req, resp);
        } catch (const std::exception & e) {
            if (!resp.finished_ && !resp.headers_sent_) {
                std::string body = std::string("{\"error\":{\"message\":\"") + e.what() + "\",\"type\":\"server_error\"}}";
                resp.send(500, "application/json", body);
            } else {
                resp.end_stream();
            }
        }
        if (!resp.finished_) resp.end_stream();
        if (!keep_alive || resp.closed_) break;
    }
    ::close(fd);
}

void HttpServer::run(const std::string & host, int port, Handler handler) {
    signal(SIGPIPE, SIG_IGN);
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    AF3_CHECK(srv >= 0, "http: socket() failed");
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        AF3_CHECK(inet_pton(AF_INET, host.c_str(), &addr.sin_addr) == 1, "http: bad bind address '%s'", host.c_str());
    }
    AF3_CHECK(::bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0, "http: bind %s:%d failed: %s",
              host.c_str(), port, strerror(errno));
    AF3_CHECK(::listen(srv, 64) == 0, "http: listen failed");
    AF3_LOG_INFO("http: listening on %s:%d\n", host.empty() ? "0.0.0.0" : host.c_str(), port);

    while (true) {
        struct sockaddr_in caddr;
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(srv, (struct sockaddr *)&caddr, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            continue;
        }
        std::thread([cfd, handler]() { handle_connection(cfd, &handler, ""); }).detach();
    }
}

} // namespace af3

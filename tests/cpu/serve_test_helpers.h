#pragma once

#include "engine/fake.h"
#include "serve/http.h"
#include "test_support.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::test {

struct NamedSseEvent {
    std::string event;
    nlohmann::json data;
};

inline std::vector<NamedSseEvent> parse_named_sse(const std::string& body) {
    std::vector<NamedSseEvent> out;
    std::string cur_event;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.starts_with("event: ")) {
            cur_event = line.substr(7);
        } else if (line.starts_with("data: ")) {
            out.push_back(NamedSseEvent{cur_event, nlohmann::json::parse(line.substr(6))});
        }
    }
    return out;
}

struct TestServer {
    FakeEngine engine;
    serve::Server server;
    httplib::Client cli;

    TestServer(FakeConfig cfg, const text::ChatFormat& fmt, serve::ServerOptions opts = {})
        : engine(std::move(cfg)), server(engine, fmt, std::move(opts)), cli("127.0.0.1", bind_port()) {
        server.start();
        cli.set_read_timeout(5, 0);
    }

    ~TestServer() { server.stop(); }

  private:
    int bind_port() {
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        return server.port();
    }
};

struct SocketGuard {
    socket_t fd = INVALID_SOCKET;
    ~SocketGuard() noexcept { close(); }
    void close() noexcept {
        if (fd != INVALID_SOCKET) {
            httplib::detail::close_socket(fd);
            fd = INVALID_SOCKET;
        }
    }
    SocketGuard() = default;
    explicit SocketGuard(socket_t s) noexcept : fd(s) {}
    SocketGuard(const SocketGuard&) = delete;
    SocketGuard& operator=(const SocketGuard&) = delete;
    SocketGuard(SocketGuard&& o) noexcept : fd(std::exchange(o.fd, INVALID_SOCKET)) {}
    SocketGuard& operator=(SocketGuard&& o) noexcept {
        if (this != &o) {
            close();
            fd = std::exchange(o.fd, INVALID_SOCKET);
        }
        return *this;
    }
};

inline socket_t connect_raw(int port) {
    httplib::Error err = httplib::Error::Success;
    const socket_t fd = httplib::detail::create_client_socket(
        "127.0.0.1", "", port, AF_INET, false, false, nullptr, 5, 0, 5, 0, 5, 0, "", err);
    SEPPIA_TEST_CHECK(fd != INVALID_SOCKET);
    return fd;
}

inline void send_all(socket_t fd, std::string_view data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const auto n = ::send(fd, data.data() + off, static_cast<int>(data.size() - off), 0);
        if (n <= 0) break;
        off += static_cast<std::size_t>(n);
    }
}

inline void raw_send_and_close(int port, std::string_view raw) {
    const socket_t fd = connect_raw(port);
    send_all(fd, raw);
    httplib::detail::drain_and_close_socket(fd);
}

}  // namespace seppia::test

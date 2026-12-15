#pragma once

#include "serve/chat.h"

#include <cstdint>
#include <memory>
#include <string>

namespace seppia::serve {

void configure_socket(std::intptr_t sock) noexcept;

class Server {
  public:
    Server(Engine& engine, const text::ChatFormat& fmt, ServerOptions options = {});
    ~Server();

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    bool bind(const std::string& host, int port);
    int port() const noexcept;
    bool listen();
    void start();
    void stop();

    const std::string& model_id() const noexcept;
    int max_model_len() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::serve

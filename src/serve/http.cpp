#include "serve/http.h"

#include "core/log.h"
#include "serve/auth.h"
#include "serve/hud_ui.h"
#include "serve/protocol.h"
#include "serve/stats_history.h"
#include "serve/web_ui.h"

#include <httplib.h>

#if defined(__linux__)
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif

#include <charconv>
#include <chrono>
#include <exception>
#include <locale>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace seppia::serve {
namespace {

#if defined(__linux__)
constexpr int k_keepalive_idle_s = 10;
constexpr int k_keepalive_interval_s = 3;
constexpr int k_keepalive_probes = 3;
constexpr unsigned int k_tcp_user_timeout_ms = 15000;

template <class T>
void set_sockopt(socket_t sock, int level, int opt, const T& val) noexcept {
    (void)::setsockopt(sock, level, opt, &val, sizeof(val));
}
#endif

void configure_socket(socket_t sock) noexcept {
    httplib::default_socket_options(sock);
#if defined(__linux__)
    const int enabled = 1;
    set_sockopt(sock, SOL_SOCKET, SO_KEEPALIVE, enabled);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPIDLE, k_keepalive_idle_s);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPINTVL, k_keepalive_interval_s);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPCNT, k_keepalive_probes);
    set_sockopt(sock, IPPROTO_TCP, TCP_USER_TIMEOUT, k_tcp_user_timeout_ms);
#endif
}

void warm_ctype_cache() {
    static std::once_flag once;
    std::call_once(once, [] {
        const auto warm = [](const std::locale& loc) {
            const auto& ct = std::use_facet<std::ctype<char>>(loc);
            for (int c = 0; c < 256; ++c) {
                (void)ct.narrow(static_cast<char>(c), '\0');
                (void)ct.widen(static_cast<char>(c));
            }
        };
        warm(std::locale::classic());
        warm(std::locale());
    });
}

std::string route_path(const httplib::Request& req) {
    std::string path = req.target.substr(0, req.target.find('?'));
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    return path;
}

}  // namespace

struct Server::Impl {
    Impl(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
        : api_key(std::move(options.api_key)),
          cors_origin(std::move(options.cors_origin)),
          stats_host(std::move(options.stats_host)),
          stats_port(options.stats_port),
          options_stats_history(options.stats_history),
          chat(engine, fmt, std::move(options)) {
        if (cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
            throw std::invalid_argument("cors_origin must not contain CR, LF, or NUL");
        }
        warm_ctype_cache();
        configure_server(http);
        const std::size_t capacity =
            options_stats_history > 0 ? static_cast<std::size_t>(options_stats_history) : 0;
        history = std::make_unique<StatsHistory>(
            [this] { return chat.live_stats_json(); }, capacity, 1.0);
        history->start();
        register_routes(http, false);
        if (stats_port > 0) {
            stats_http = std::make_unique<httplib::Server>();
            configure_server(*stats_http);
            register_routes(*stats_http, true);
        }
    }

    ~Impl() { stop(); }

    void configure_server(httplib::Server& server) {
        server.new_task_queue = [] { return new httplib::ThreadPool(8, 1024); };
        server.set_socket_options(configure_socket);
        server.set_exception_handler([this](const httplib::Request&, httplib::Response& res,
                                            std::exception_ptr ep) {
            std::string msg = "internal server error";
            try {
                if (ep) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                msg = std::string("internal error: ") + e.what();
            } catch (...) {
            }
            log::error(msg);
            apply_cors(res);
            send_json(res, 500, error_body(500, msg));
        });
    }

    void apply_cors(httplib::Response& res) const {
        if (!cors_origin.empty()) {
            res.set_header("Access-Control-Allow-Origin", cors_origin);
        }
    }

    void handle_options(const httplib::Request&, httplib::Response& res) const {
        if (cors_origin.empty()) {
            res.status = 405;
            return;
        }
        res.status = 204;
        res.set_header("Access-Control-Allow-Origin", cors_origin);
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers",
                       "Authorization, Content-Type, X-API-Key, anthropic-version");
        res.set_header("Access-Control-Max-Age", "86400");
    }

    void register_routes(httplib::Server& server, bool panel_only) {
        server.Options(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
            handle_options(req, res);
        });
        server.Get(R"(.*)", [this, panel_only](const httplib::Request& req, httplib::Response& res) {
            apply_cors(res);
            handle_get(req, res, panel_only);
        });
        server.Post(R"(.*)", [this, panel_only](const httplib::Request& req, httplib::Response& res) {
            apply_cors(res);
            if (panel_only) {
                send_json(res, 404, error_body(404, "no POST routes on the stats listener"));
                return;
            }
            handle_post(req, res);
        });
    }

    bool authorize(const httplib::Request& req, httplib::Response& res, std::string_view path,
                   bool panel_only) const {
        if (panel_only && (path == "/hud" || path == "/health" || path.starts_with("/v1/stats"))) {
            return true;
        }
        if (api_key.empty() || !route_needs_key(path)) return true;
        const std::string x_api_key = req.get_header_value("x-api-key");
        const std::string authorization = req.get_header_value("Authorization");
        if (keys_match(presented_key(x_api_key, authorization), api_key)) return true;

        const ApiProtocol protocol = (path == "/v1/messages" || path == "/v1/messages/count_tokens")
                                         ? ApiProtocol::anthropic_messages
                                         : ApiProtocol::chat_completions;
        res.set_header("WWW-Authenticate", "Bearer");
        send_json(res, 401, protocol_error_body(protocol, 401, "missing or invalid API key"));
        return false;
    }

    void handle_get(const httplib::Request& req, httplib::Response& res, bool panel_only) {
        const std::string path = route_path(req);
        if (!authorize(req, res, path, panel_only)) return;
        if (panel_only && path == "/") {
            handle_hud_page(res);
        } else if (path == "/hud") {
            handle_hud_page(res);
        } else if (path == "/" || path == "/index.html") {
            res.status = 200;
            res.set_header("Cache-Control", "no-cache");
            res.set_content(k_web_ui_html.data(), k_web_ui_html.size(), "text/html; charset=utf-8");
        } else if (path == "/health") {
            send_json(res, 200, chat.health_json());
        } else if (path == "/v1/models") {
            send_json(res, 200, Json{{"object", "list"}, {"data", Json::array({chat.model_card()})}});
        } else if (path == "/v1/models/" + chat.model_id()) {
            send_json(res, 200, chat.model_card());
        } else if (path == "/v1/stats") {
            send_json(res, 200, chat.live_stats_json());
        } else if (path == "/v1/stats/history") {
            send_json(res, 200, history ? history->snapshot_json() : Json{{"samples", Json::array()}});
        } else if (path == "/v1/stats/stream") {
            handle_stats_stream(req, res);
        } else if (path == "/v1/logs") {
            Json arr = Json::array();
            for (const log::Entry& e : log::recent(200)) {
                arr.push_back(Json{
                    {"seq", e.seq},
                    {"time", e.time},
                    {"level", e.level},
                    {"msg", e.message},
                });
            }
            send_json(res, 200, Json{{"logs", std::move(arr)}});
        } else {
            send_json(res, 404, error_body(404, "no route for GET " + path));
        }
    }

    void handle_hud_page(httplib::Response& res) const {
        res.status = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_content(k_hud_ui_html.data(), k_hud_ui_html.size(), "text/html; charset=utf-8");
    }

    void handle_stats_stream(const httplib::Request& req, httplib::Response& res) const {
        int limit = 0;
        const std::size_t qpos = req.target.find('?');
        if (qpos != std::string::npos) {
            const std::string query = req.target.substr(qpos + 1);
            const std::size_t npos = query.find("n=");
            if (npos == 0 || (npos != std::string::npos && query[npos - 1] == '&')) {
                const char* first = query.data() + npos + 2;
                int value = 0;
                const auto parsed = std::from_chars(first, query.data() + query.size(), value);
                if (parsed.ec == std::errc{} && value >= 0) limit = value;
            }
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, limit](std::size_t, httplib::DataSink& sink) -> bool {
                try {
                    for (int sent = 0; limit == 0 || sent < limit; ++sent) {
                        if (!sink.is_writable()) return false;
                        const std::string payload = "data: " + dump(chat.live_stats_json()) + "\n\n";
                        if (!sink.write(payload.data(), payload.size())) return false;
                        if (limit != 0 && sent + 1 >= limit) break;
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                    }
                    const std::string done = "data: [DONE]\n\n";
                    if (!sink.write(done.data(), done.size())) return false;
                    sink.done();
                    return true;
                } catch (...) {
                    return false;
                }
            },
            [](bool) {});
    }

    void handle_post(const httplib::Request& req, httplib::Response& res) {
        const std::string path = route_path(req);
        if (!authorize(req, res, path, false)) return;
        if (path == "/v1/chat/completions") {
            chat.handle_completions(req, res);
        } else if (path == "/v1/messages") {
            chat.handle_messages(req, res);
        } else if (path == "/v1/messages/count_tokens") {
            chat.handle_count_tokens(req, res);
        } else if (path == "/v1/responses") {
            chat.handle_responses(req, res);
        } else {
            send_json(res, 404, error_body(404, "no route for POST " + path));
        }
    }

    void start_stats() {
        std::lock_guard lock(stop_mu);
        if (!stats_http || stats_thread.joinable()) return;
        stats_thread = std::thread([this] { stats_http->listen_after_bind(); });
        stats_http->wait_until_ready();
    }

    void stop_stats() {
        std::lock_guard lock(stop_mu);
        if (!stats_http) return;
        stats_http->stop();
        if (stats_thread.joinable()) stats_thread.join();
    }

    void stop() {
        std::lock_guard lock(stop_mu);
        if (history) history->stop();
        chat.close();
        http.stop();
        if (stats_http) {
            stats_http->stop();
            if (stats_thread.joinable()) stats_thread.join();
        }
        if (thread.joinable()) thread.join();
    }

    const std::string api_key;
    const std::string cors_origin;
    std::string stats_host;
    int stats_port = 0;
    int options_stats_history = 240;
    int stats_bound_port = 0;
    ChatService chat;
    httplib::Server http;
    int port = 0;
    std::unique_ptr<httplib::Server> stats_http;
    std::unique_ptr<StatsHistory> history;
    std::thread stats_thread;
    std::mutex stop_mu;
    std::thread thread;
};

Server::Server(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : impl_(std::make_unique<Impl>(engine, fmt, std::move(options))) {}

Server::~Server() = default;

bool Server::bind(const std::string& host, int port) {
    if (port == 0) {
        impl_->port = impl_->http.bind_to_any_port(host);
        if (impl_->port <= 0) return false;
    } else {
        impl_->port = port;
        if (!impl_->http.bind_to_port(host, port)) return false;
    }
    if (impl_->stats_http) {
        const std::string& bind_host = impl_->stats_host.empty() ? host : impl_->stats_host;
        if (!impl_->stats_http->bind_to_port(bind_host, impl_->stats_port)) return false;
        impl_->stats_bound_port = impl_->stats_port;
    }
    return true;
}

int Server::port() const noexcept { return impl_->port; }

int Server::stats_port() const noexcept { return impl_->stats_bound_port; }

bool Server::listen() {
    impl_->start_stats();
    const bool ok = impl_->http.listen_after_bind();
    impl_->stop_stats();
    return ok;
}

void Server::start() {
    impl_->start_stats();
    impl_->thread = std::thread([this] { impl_->http.listen_after_bind(); });
    impl_->http.wait_until_ready();
}

void Server::stop() { impl_->stop(); }

const std::string& Server::model_id() const noexcept { return impl_->chat.model_id(); }

int Server::max_model_len() const noexcept { return impl_->chat.max_model_len(); }

}  // namespace seppia::serve

#include "serve/http.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/admin_ui.h"
#include "serve/auth.h"
#include "serve/i18n.h"
#include "serve/protocol.h"
#include "serve/reactor.h"
#include "serve/routes.h"
#include "serve/telemetry.h"
#include "serve/trace.h"
#include "serve/web_ui.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

RejectReason reject_reason_for_reactor_status(int status) noexcept {
    switch (status) {
        case 411: return RejectReason::length_required;
        case 413: return RejectReason::payload_too_large;
        case 431: return RejectReason::header_too_large;
        case 503: return RejectReason::server_busy;
        default: return RejectReason::bad_request;
    }
}

bool valid_header_token(std::string_view s) noexcept {
    if (s.empty() || s.size() > 64) return false;
    for (unsigned char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

std::string format_cors_allow_headers(std::string_view requested_headers) {
    std::string out =
        "Authorization, Content-Type, X-API-Key, X-Request-Id, "
        "X-Seppia-Cache-Namespace, anthropic-version, anthropic-beta, "
        "anthropic-dangerous-direct-browser-access, openai-beta, openai-organization, "
        "openai-project, traceparent, x-stainless-arch, x-stainless-async, "
        "x-stainless-helper-method, x-stainless-lang, x-stainless-os, "
        "x-stainless-package-version, x-stainless-retry-count, x-stainless-runtime, "
        "x-stainless-runtime-version, x-stainless-timeout";
    if (requested_headers.empty()) return out;
    std::unordered_set<std::string> seen;
    for (std::string_view base_tok : parse::split(out, ',')) {
        seen.insert(parse::ascii_lower(parse::trim_ascii(base_tok)));
    }
    int added = 0;
    for (std::string_view tok : parse::split(requested_headers, ',')) {
        if (added >= 16) break;
        tok = parse::trim_ascii(tok);
        if (!valid_header_token(tok)) continue;
        const std::string low = parse::ascii_lower(tok);
        if (!low.starts_with("x-stainless-")) continue;
        if (!seen.insert(low).second) continue;
        out += ", ";
        out += low;
        ++added;
    }
    return out;
}

bool hosts_collide(std::string_view a, std::string_view b) noexcept {
    auto norm = [](std::string_view s) {
        s = parse::trim_ascii(s);
        if (s.size() >= 2 && s.front() == '[' && s.back() == ']') s = s.substr(1, s.size() - 2);
        return parse::ascii_lower(s);
    };
    const std::string la = norm(a);
    const std::string lb = norm(b);
    return la == lb || la == "0.0.0.0" || lb == "0.0.0.0" || la == "::" || lb == "::";
}

int parse_sse_limit(std::string_view query) noexcept {
    const std::string_view raw = parse_query_param(query, "n");
    if (raw.empty()) return 0;
    int val = 0;
    const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), val, 10);
    if (ec != std::errc{} || ptr != raw.data() + raw.size() || val <= 0) return 0;
    return std::min(val, 10000);
}

std::filesystem::path canonicalize_lora_dir(const std::filesystem::path& p) {
    if (p.empty()) return {};
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::canonical(p, ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) {
        throw std::invalid_argument("--lora-dir does not exist or is not a directory");
    }
    return canon;
}

HistorySample collect_history_sample(const ModelRouter& router) {
    HistorySample sample{};
    sample.ts_utc = os::utc_time_iso8601_ms();
    sample.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
    const std::vector<ModelSnapshot> snapshots = router.list();
    std::vector<int> devices;
    for (const ModelSnapshot& snapshot : snapshots) {
        if (snapshot.phase == ModelPhase::ready) {
            sample.running += snapshot.queue.running;
            sample.waiting += snapshot.queue.waiting;
        }
        for (int d : snapshot.device_indices) {
            if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.push_back(d);
        }
        if (snapshot.phase == ModelPhase::ready && snapshot.live.has_value()) {
            const LiveStats& live = *snapshot.live;
            sample.kv_used_tokens = live.used_ctx_tokens;
            sample.kv_max_tokens = live.max_ctx_tokens;
            sample.batch_size = std::max(sample.batch_size, live.batch_size_current);
            if (live.max_ctx_tokens > 0) {
                sample.kv_l1_ratio = std::clamp(static_cast<double>(live.used_ctx_tokens) /
                                                    static_cast<double>(live.max_ctx_tokens),
                                                0.0, 1.0);
            }
            if (live.parking.host.has_value() && live.parking.host->budget_bytes > 0) {
                sample.kv_l2_ratio =
                    std::clamp(static_cast<double>(live.parking.host->used_bytes) /
                                   static_cast<double>(live.parking.host->budget_bytes),
                               0.0, 1.0);
            }
            if (live.parking.disk.has_value() && live.parking.disk->budget_bytes > 0) {
                sample.kv_l3_ratio =
                    std::clamp(static_cast<double>(live.parking.disk->used_bytes) /
                                   static_cast<double>(live.parking.disk->budget_bytes),
                               0.0, 1.0);
            }
            const GenerateStats& last = live.last_request;
            if (last.decode_s > 0.0 && last.generated_tokens > 1) {
                sample.decode_tok_s = static_cast<double>(last.generated_tokens - 1) / last.decode_s;
            }
            const int prefilled = std::max(0, last.prompt_tokens - last.reused_tokens);
            if (last.prefill_s > 0.0 && prefilled > 0) {
                sample.prefill_tok_s = static_cast<double>(prefilled) / last.prefill_s;
            }
            if (last.spec_rounds > 0) {
                sample.spec_accept_rate = static_cast<double>(last.spec_accepted_tokens) /
                                          static_cast<double>(last.spec_rounds);
            }
        }
    }
    std::sort(devices.begin(), devices.end());
    const telemetry::Snapshot system_snapshot = telemetry::sample(devices.empty() ? 0 : devices[0]);
    sample.ram_used_bytes = system_snapshot.system.ram_used_bytes;
    sample.ram_total_bytes = system_snapshot.system.ram_total_bytes;
    sample.cpu_pct = system_snapshot.system.cpu_pct;

    if (devices.empty()) devices.push_back(0);
    for (int d : devices) {
        const telemetry::GpuMetrics gpu_metrics =
            (d == devices[0]) ? system_snapshot.gpu : telemetry::sample_gpu(d);
        sample.gpus.push_back(GpuHistorySample{
            .device_index = d,
            .vram_used_bytes = gpu_metrics.vram_used_bytes,
            .vram_total_bytes = gpu_metrics.vram_total_bytes,
            .util_pct = gpu_metrics.util_pct,
            .mem_util_pct = gpu_metrics.mem_util_pct,
            .temp_c = gpu_metrics.temp_c,
            .power_w = gpu_metrics.power_w,
            .throttle_mask = gpu_metrics.throttle_reasons_mask,
        });
    }
    return sample;
}

}  // namespace

struct Server::Impl {
    struct ListenerRoutes final : HttpRoutes {
        Impl* owner = nullptr;
        bool is_admin = false;

        ListenerRoutes(Impl* owner_in, bool is_admin_in) noexcept
            : owner(owner_in), is_admin(is_admin_in) {}

        bool is_fast(const HttpRequest& request) const noexcept override {
            return owner->is_fast_route(request, is_admin);
        }
        HttpResponse on_fast(const HttpRequest& request) override {
            return owner->on_fast(request, is_admin);
        }
        void on_async(HttpRequest request, AsyncResponseHandle handle) override {
            owner->on_async(std::move(request), std::move(handle), is_admin);
        }
        void on_reject(int status) noexcept override {
            owner->metrics.record_rejection(reject_reason_for_reactor_status(status));
        }
    };

    ModelRouter& router;
    Metrics metrics;
    std::shared_ptr<StatsHistory> stats_history;
    RateLimit rate_limit;
    const std::string api_key;
    const std::string admin_api_key;
    const std::string cors_origin;
    const std::string admin_host;
    const std::string default_lang;
    const int configured_admin_port;
    const bool has_admin_listener;
    const bool zdr;
    const bool lazy_models;
    const int stats_interval_ms;
    const AsyncServerOptions http_opts;
    ServerGate gate;
    Chat chat;
    ListenerRoutes public_routes;
    ListenerRoutes admin_routes;
    std::unique_ptr<AsyncServer> public_server;
    std::unique_ptr<AsyncServer> admin_server;
    std::unique_ptr<Admin> admin;
    std::string bound_public_host;
    std::mutex stop_mu;
    std::condition_variable stop_cv;
    std::atomic<bool> cancel_grace_wait{false};
    bool stop_in_progress = false;
    bool stopped = false;
    bool started = false;
    std::atomic<log::EntrySinkId> log_sink_id{0};
    std::mutex admin_cancel_mu;
    std::vector<std::weak_ptr<std::atomic<uint8_t>>> admin_cancels;

    Impl(ModelRouter& router_in, ServerOptions options)
        : router(router_in),
          stats_history(std::make_shared<StatsHistory>(options.stats_history_capacity,
                                                       options.stats_history_interval_ms,
                                                       options.zdr)),
          rate_limit(options.rpm_limit, options.tpm_limit),
          api_key(options.api_key),
          admin_api_key(options.admin_api_key),
          cors_origin(options.cors_origin),
          admin_host(options.admin_host.empty() ? std::string("127.0.0.1") : options.admin_host),
          default_lang(options.default_lang.empty() ? std::string("en") : options.default_lang),
          configured_admin_port(options.admin_port),
          has_admin_listener(options.admin_port > 0 || options.separate_admin_listener),
          zdr(options.zdr),
          lazy_models(options.lazy_models),
          stats_interval_ms(options.stats_history_interval_ms),
          http_opts(options.http),
          gate(options.initially_ready ? ServerPhase::ready : ServerPhase::loading),
          chat(router, metrics, options, stats_history.get(), &rate_limit),
          public_routes{this, false},
          admin_routes{this, true} {
        if (cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
            throw std::invalid_argument("cors_origin must not contain CR, LF, or NUL");
        }
        if (configured_admin_port < 0 || configured_admin_port > 65535) {
            throw std::invalid_argument("admin_port must be in [0, 65535]");
        }
        const std::filesystem::path canonical_lora_dir = canonicalize_lora_dir(options.lora_dir);

        public_server = std::make_unique<AsyncServer>(http_opts, public_routes);
        if (has_admin_listener) {
            admin_server = std::make_unique<AsyncServer>(http_opts, admin_routes);
        }

        AdminConfig admin_config{
            .canonical_lora_dir = canonical_lora_dir,
            .initial_limits =
                RuntimeLimits{
                    .max_queue = router.max_queue(),
                    .max_batch = std::max(1, router.active_max_batch()),
                    .max_connections = std::max(1, http_opts.max_connections),
                    .rpm_limit = std::max(0, options.rpm_limit),
                    .tpm_limit = std::max(0, options.tpm_limit),
                },
            .zdr = zdr,
        };
        admin = std::make_unique<Admin>(gate, router, &chat, &chat.caches(), public_server.get(),
                                        &metrics, &rate_limit, std::move(admin_config));
    }

    ~Impl() noexcept { stop_and_drain(0.0); }

    void register_admin_cancel(const std::shared_ptr<std::atomic<uint8_t>>& token) {
        std::lock_guard lock(admin_cancel_mu);
        admin_cancels.erase(
            std::remove_if(admin_cancels.begin(), admin_cancels.end(),
                           [](const auto& w) { return w.expired(); }),
            admin_cancels.end());
        admin_cancels.push_back(token);
    }

    void cancel_all_admin_ops(CancelReason reason) noexcept {
        std::vector<std::shared_ptr<std::atomic<uint8_t>>> live;
        {
            std::lock_guard lock(admin_cancel_mu);
            for (const auto& w : admin_cancels) {
                if (auto p = w.lock()) live.push_back(std::move(p));
            }
            admin_cancels.clear();
        }
        for (const auto& p : live) {
            uint8_t expected = 0;
            p->compare_exchange_strong(expected, static_cast<uint8_t>(reason),
                                       std::memory_order_acq_rel, std::memory_order_acquire);
        }
    }

    bool is_fast_route(const HttpRequest& request, bool is_admin_listener) const noexcept {
        if (request.method == "OPTIONS") return true;
        const RouteMatch matched =
            match_route(request.path, has_admin_listener, is_admin_listener);
        if (!matched.route) {
            return request.method == "GET" || (!is_admin_listener && request.method == "HEAD");
        }
        return route_is_fast(*matched.route, request.method, is_admin_listener);
    }

    void append_listener_headers(std::vector<std::pair<std::string, std::string>>& headers,
                                 bool is_admin_listener) const {
        if (is_admin_listener) {
            headers.emplace_back("X-Frame-Options", "DENY");
            headers.emplace_back("Content-Security-Policy", "frame-ancestors 'none'");
        } else if (!cors_origin.empty()) {
            headers.emplace_back("Access-Control-Allow-Origin", cors_origin);
        }
    }

    std::vector<std::pair<std::string, std::string>> base_headers(
        const std::string& request_id, const Trace& trace, bool is_admin_listener) const {
        std::vector<std::pair<std::string, std::string>> headers;
        headers.emplace_back("X-Request-Id", request_id);
        headers.emplace_back("traceparent", format_traceparent(trace));
        append_listener_headers(headers, is_admin_listener);
        return headers;
    }

    HttpResponse make_not_found(const HttpRequest& request, bool is_admin_listener,
                                std::vector<std::pair<std::string, std::string>> headers = {}) {
        metrics.record_rejection(RejectReason::not_found);
        if (headers.empty() && is_admin_listener) append_listener_headers(headers, true);
        return make_json_response(
            404, error_body(404, "no route for " + request.method + " " + request.path),
            std::move(headers));
    }

    bool prepare_request(const HttpRequest& request, const RouteSpec* matched_route,
                         bool is_admin_listener, std::string& request_id, Trace& trace,
                         std::vector<std::pair<std::string, std::string>>& headers,
                         HttpResponse& reject_out, std::string& presented_key_out) {
        const ApiProtocol protocol =
            matched_route ? matched_route->protocol : route_protocol_for_path(request.path);
        trace = parse_traceparent(request.header("traceparent"));
        bool invalid_crlf = false;
        request_id = resolve_request_id(request.header("X-Request-Id"), invalid_crlf);
        if (invalid_crlf) {
            metrics.record_rejection(RejectReason::bad_request);
            headers.clear();
            append_listener_headers(headers, is_admin_listener);
            reject_out = make_json_response(
                400,
                protocol_error_body(protocol, 400, "invalid X-Request-Id header", "X-Request-Id"),
                headers);
            return false;
        }
        headers = base_headers(request_id, trace, is_admin_listener);
        auto reject_with = [&](int code, RejectReason reason, std::string_view message,
                               bool send_auth_header = false) {
            metrics.record_rejection(reason);
            if (send_auth_header) headers.emplace_back("WWW-Authenticate", "Bearer");
            const Json error_json = is_admin_listener ? error_body(code, message)
                                                      : protocol_error_body(protocol, code, message);
            reject_out = make_json_response(code, error_json, headers);
            return false;
        };

        if (is_admin_listener) {
            if (request.method == "OPTIONS") {
                return reject_with(403, RejectReason::forbidden, "admin CORS disabled");
            }
            if (is_loopback_host(admin_host) && !is_loopback_host_header(request.header("Host"))) {
                return reject_with(403, RejectReason::forbidden,
                                   "invalid Host header for loopback admin");
            }
            if (!is_same_origin_or_absent(request.header("Origin"), request.header("Host"))) {
                return reject_with(403, RejectReason::forbidden, "cross-origin request blocked");
            }
            if (has_forbidden_query_key(request.query)) {
                return reject_with(401, RejectReason::unauthorized,
                                   "API keys in query string are forbidden", true);
            }
            presented_key_out = std::string(presented_admin_key(
                request.header("X-Admin-Key"), request.header("X-API-Key"),
                request.header("Authorization")));
            const bool needs_key = matched_route != nullptr && route_needs_key(*matched_route);
            if (!admin_api_key.empty() && needs_key &&
                !keys_match(presented_key_out, admin_api_key)) {
                return reject_with(401, RejectReason::unauthorized,
                                   "missing or invalid admin API key", true);
            }
            return true;
        }

        presented_key_out =
            std::string(presented_key(request.header("x-api-key"), request.header("Authorization")));
        if (request.method == "OPTIONS") return true;
        const bool needs_key = matched_route != nullptr && route_needs_key(*matched_route);
        if (needs_key && has_forbidden_query_key(request.query)) {
            return reject_with(401, RejectReason::unauthorized,
                               "API keys in query string are forbidden", true);
        }
        if (!api_key.empty() && needs_key && !keys_match(presented_key_out, api_key)) {
            return reject_with(401, RejectReason::unauthorized, "missing or invalid API key", true);
        }
        return true;
    }

    HttpResponse on_options(const HttpRequest& request, const RouteSpec* matched_route,
                            std::vector<std::pair<std::string, std::string>> headers) const {
        HttpResponse response;
        response.headers = std::move(headers);
        if (cors_origin.empty()) {
            response.status = 405;
            if (matched_route != nullptr) {
                response.set_header("Allow",
                                    std::string(allow_header_for(*matched_route, false, false)));
            }
            const ApiProtocol protocol =
                matched_route ? matched_route->protocol : route_protocol_for_path(request.path);
            response.body = dump(protocol_error_body(protocol, 405, "CORS preflight disabled"));
            return response;
        }
        response.status = 204;
        response.set_header("Access-Control-Allow-Origin", cors_origin);
        response.set_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS");
        response.set_header("Access-Control-Allow-Headers",
                            format_cors_allow_headers(
                                request.header("Access-Control-Request-Headers")));
        response.set_header("Access-Control-Max-Age", "86400");
        return response;
    }

    HttpResponse serve_html(const HttpRequest& request, std::string_view template_html,
                            bool read_only,
                            std::vector<std::pair<std::string, std::string>> headers) const {
        const std::string_view query_lang = parse_query_param(request.query, "lang");
        const std::string_view matched_query = match_locale(query_lang);
        const std::string_view locale = pick_locale(query_lang, request.header("Cookie"),
                                                    request.header("Accept-Language"), default_lang);
        HttpResponse response;
        response.status = 200;
        response.content_type = "text/html; charset=utf-8";
        response.headers = std::move(headers);
        response.set_header("Cache-Control", "no-cache");
        if (!matched_query.empty()) {
            response.set_header("Set-Cookie",
                                "seppia_lang=" + std::string(matched_query) +
                                    "; Path=/; SameSite=Lax");
        }
        response.body = format_localized_html(template_html, locale, read_only);
        return response;
    }

    HttpResponse on_fast(const HttpRequest& request, bool is_admin_listener) {
        const bool is_head = (!is_admin_listener && request.method == "HEAD");
        auto finalize_fast = [is_head](HttpResponse response) -> HttpResponse {
            if (is_head && response.status != 204) {
                response.set_header("Content-Length", std::to_string(response.body.size()));
                response.body.clear();
            }
            return response;
        };
        const RouteMatch matched =
            match_route(request.path, has_admin_listener, is_admin_listener);
        if (request.method != "OPTIONS" && !matched.route) {
            return finalize_fast(make_not_found(request, is_admin_listener));
        }
        std::string request_id;
        std::string presented;
        Trace trace{};
        std::vector<std::pair<std::string, std::string>> headers;
        HttpResponse reject;
        if (!prepare_request(request, matched.route, is_admin_listener, request_id, trace, headers,
                             reject, presented)) {
            return finalize_fast(std::move(reject));
        }
        if (request.method == "OPTIONS") return on_options(request, matched.route, std::move(headers));

        const ServerPhase current_phase = gate.phase();
        const bool is_draining =
            (current_phase == ServerPhase::draining || current_phase == ServerPhase::stopped);
        const bool any_unhealthy = router.has_unhealthy_model();
        const bool all_failed = router.all_models_failed();
        const int ready_models = router.ready_count();
        const bool is_ready = current_phase == ServerPhase::ready && !any_unhealthy &&
                              (ready_models > 0 || (lazy_models && !all_failed));

        switch (matched.route->id) {
            case RouteId::livez:
                return finalize_fast(make_json_response(
                    200, Json{{"status", "ok"}, {"alive", true}}, std::move(headers)));
            case RouteId::ready:
            case RouteId::readyz: {
                if (!is_ready) headers.emplace_back("Retry-After", "2");
                const char* status_text = is_ready        ? "ok"
                                          : is_draining   ? "draining"
                                          : any_unhealthy ? "unhealthy"
                                          : all_failed    ? "load_failed"
                                                          : "loading";
                return finalize_fast(make_json_response(
                    is_ready ? 200 : 503,
                    Json{{"status", status_text},
                         {"ready", is_ready},
                         {"models_ready", ready_models}},
                    std::move(headers)));
            }
            case RouteId::health:
                return finalize_fast(make_json_response(
                    200, chat.health_json(is_ready, is_draining), std::move(headers)));
            case RouteId::openapi: {
                HttpResponse response;
                response.status = 200;
                response.content_type = "application/json; charset=utf-8";
                response.headers = std::move(headers);
                response.body = openapi_spec_json();
                return finalize_fast(std::move(response));
            }
            case RouteId::metrics: {
                HttpResponse response;
                response.status = 200;
                response.content_type = "text/plain; version=0.0.4; charset=utf-8";
                response.headers = std::move(headers);
                response.body = metrics.format_prometheus(&router);
                return finalize_fast(std::move(response));
            }
            case RouteId::web_ui_root:
            case RouteId::web_ui_index:
                return finalize_fast(serve_html(request, k_web_ui_html, false, std::move(headers)));
            case RouteId::hud:
                return finalize_fast(
                    serve_html(request, k_admin_ui_html, !is_admin_listener, std::move(headers)));
            case RouteId::admin_ui:
                return finalize_fast(serve_html(request, k_admin_ui_html, false, std::move(headers)));
            case RouteId::models_list_v1:
            case RouteId::models_list_legacy:
                return finalize_fast(
                    make_json_response(200, chat.models_list_json(), std::move(headers)));
            case RouteId::model_card_v1:
            case RouteId::model_card_legacy: {
                if (auto card = chat.model_card_by_id(matched.param)) {
                    return finalize_fast(make_json_response(200, *card, std::move(headers)));
                }
                metrics.record_rejection(RejectReason::unknown_model);
                return finalize_fast(make_json_response(
                    404, error_body(404, "model not found: " + std::string(matched.param), "model"),
                    std::move(headers)));
            }
            case RouteId::stats:
                return finalize_fast(
                    make_json_response(200, chat.live_stats_json(), std::move(headers)));
            case RouteId::stats_history:
                return finalize_fast(make_json_response(
                    200, stats_history->history_json(&metrics), std::move(headers)));
            case RouteId::logs: {
                Json logs = Json::array();
                if (!(chat.is_zdr() && matched.route->zdr_redacts_body)) {
                    for (const log::Entry& e : log::recent(200)) {
                        logs.push_back(Json{
                            {"seq", e.seq},
                            {"time", e.time},
                            {"ts_utc", e.ts_utc},
                            {"level", e.level},
                            {"msg", e.message},
                            {"request_id", e.request_id},
                            {"trace_id", e.trace_id},
                            {"span_id", e.span_id},
                            {"model", e.model},
                        });
                    }
                }
                return finalize_fast(
                    make_json_response(200, Json{{"logs", std::move(logs)}}, std::move(headers)));
            }
            case RouteId::admin_requests:
            case RouteId::admin_limits:
            case RouteId::admin_request_cancel:
                return admin->on_request(request, std::move(headers));
            case RouteId::chat_completions:
            case RouteId::completions:
            case RouteId::responses:
            case RouteId::messages:
            case RouteId::messages_count_tokens:
            case RouteId::admin_events:
            case RouteId::admin_drain:
            case RouteId::admin_resume:
            case RouteId::admin_cache_flush:
            case RouteId::admin_cache_park:
            case RouteId::admin_models_load:
            case RouteId::admin_models_unload:
            case RouteId::admin_models_sleep:
            case RouteId::admin_models_wake:
            case RouteId::admin_lora_load:
            case RouteId::admin_lora_unload:
                break;
        }
        return finalize_fast(make_not_found(request, is_admin_listener, std::move(headers)));
    }

    void on_async(HttpRequest request, AsyncResponseHandle handle, bool is_admin_listener) {
        const RouteMatch matched =
            match_route(request.path, has_admin_listener, is_admin_listener);
        if (!matched.route) {
            handle.send(make_not_found(request, is_admin_listener));
            return;
        }
        const RouteSpec& route = *matched.route;
        std::string request_id;
        std::string presented;
        Trace trace{};
        std::vector<std::pair<std::string, std::string>> headers;
        HttpResponse reject;
        if (!prepare_request(request, &route, is_admin_listener, request_id, trace, headers, reject,
                             presented)) {
            handle.send(std::move(reject));
            return;
        }

        if (is_admin_listener) {
            if (route.id == RouteId::admin_events && request.method == "GET") {
                const int max_events = parse_sse_limit(request.query);
                if (!stats_history->attach_sse(handle, std::move(headers), max_events)) {
                    metrics.record_rejection(RejectReason::server_busy);
                    handle.send(make_json_response(
                        503, error_body(503, "max admin SSE subscribers reached")));
                }
                return;
            }
            auto cancel_reason = std::make_shared<std::atomic<uint8_t>>(0);
            register_admin_cancel(cancel_reason);
            handle.set_disconnect_callback([this, cancel_reason] {
                uint8_t expected = 0;
                cancel_reason->compare_exchange_strong(
                    expected, static_cast<uint8_t>(CancelReason::client_disconnect),
                    std::memory_order_acq_rel, std::memory_order_acquire);
                gate.notify_waiters();
            });
            handle.send(
                admin->on_request(request, std::move(headers), CancelToken{cancel_reason.get()}));
            return;
        }

        if (!route_allows_method(route, request.method, false)) {
            metrics.record_rejection(RejectReason::bad_request);
            headers.emplace_back("Allow",
                                 std::string(allow_header_for(route, false, !cors_origin.empty())));
            handle.send(make_json_response(
                405,
                protocol_error_body(route.protocol, 405, "method not allowed for " + request.path),
                std::move(headers)));
            return;
        }

        RequestPin pin;
        if (!route.allow_during_drain) {
            ServerPhase current_phase = ServerPhase::ready;
            pin = gate.try_admit(&current_phase);
            if (!pin) {
                const bool draining =
                    current_phase == ServerPhase::draining || current_phase == ServerPhase::stopped;
                metrics.record_rejection(draining ? RejectReason::draining
                                                  : RejectReason::server_busy);
                headers.emplace_back("Retry-After", "2");
                handle.send(make_json_response(
                    503,
                    protocol_error_body(route.protocol, 503,
                                        draining ? "server is draining" : "server is loading models"),
                    std::move(headers)));
                return;
            }
        }

        switch (route.id) {
            case RouteId::messages_count_tokens:
                chat.submit_count_tokens(std::move(request), std::move(handle), std::move(headers),
                                         presented, std::move(pin));
                return;
            case RouteId::chat_completions:
            case RouteId::completions:
            case RouteId::responses:
            case RouteId::messages:
                chat.submit(std::move(request), std::move(handle), route.protocol,
                            std::move(request_id), trace, std::move(headers), presented,
                            std::move(pin));
                return;
            case RouteId::livez:
            case RouteId::ready:
            case RouteId::readyz:
            case RouteId::health:
            case RouteId::openapi:
            case RouteId::web_ui_root:
            case RouteId::web_ui_index:
            case RouteId::hud:
            case RouteId::admin_ui:
            case RouteId::models_list_v1:
            case RouteId::models_list_legacy:
            case RouteId::model_card_v1:
            case RouteId::model_card_legacy:
            case RouteId::stats:
            case RouteId::stats_history:
            case RouteId::logs:
            case RouteId::metrics:
            case RouteId::admin_events:
            case RouteId::admin_requests:
            case RouteId::admin_request_cancel:
            case RouteId::admin_drain:
            case RouteId::admin_resume:
            case RouteId::admin_cache_flush:
            case RouteId::admin_cache_park:
            case RouteId::admin_models_load:
            case RouteId::admin_models_unload:
            case RouteId::admin_models_sleep:
            case RouteId::admin_models_wake:
            case RouteId::admin_lora_load:
            case RouteId::admin_lora_unload:
            case RouteId::admin_limits:
                break;
        }
        handle.send(make_not_found(request, is_admin_listener, std::move(headers)));
    }

    void start_background_telemetry_locked() {
        if (!chat.is_zdr() && log_sink_id.load(std::memory_order_acquire) == 0) {
            std::weak_ptr<StatsHistory> weak = stats_history;
            log_sink_id.store(
                log::add_entry_sink([weak](const log::Entry& e) {
                    if (auto sh = weak.lock()) sh->record_log(e);
                }),
                std::memory_order_release);
        }
        if (stats_history->capacity() > 0) {
            stats_history->start_sampler([this] { return collect_history_sample(router); },
                                         stats_interval_ms);
        }
    }

    bool start_servers() {
        std::lock_guard lock(stop_mu);
        if (stop_in_progress || stopped || gate.phase() == ServerPhase::stopped) {
            return false;
        }
        if (started) return true;
        start_background_telemetry_locked();
        try {
            if (admin_server) admin_server->start();
            public_server->start();
        } catch (...) {
            if (public_server) public_server->stop();
            if (admin_server) admin_server->stop();
            stats_history->stop_sampler();
            log::remove_entry_sink(log_sink_id.exchange(0, std::memory_order_acq_rel));
            stats_history->close_all_sse();
            throw;
        }
        started = true;
        return true;
    }

    bool bind(const std::string& host, int port) {
        if (configured_admin_port > 0 && port > 0 && configured_admin_port == port &&
            hosts_collide(host, admin_host)) {
            throw std::invalid_argument("--admin-port must not collide with --port on the same host");
        }
        bound_public_host = host;
        if (!public_server->bind(host, port)) return false;
        if (admin_server) {
            if (!admin_server->bind(admin_host, configured_admin_port)) {
                public_server->stop();
                return false;
            }
        }
        return true;
    }

    void stop_and_drain(double timeout_s) noexcept {
        {
            std::unique_lock lock(stop_mu);
            if (stopped) return;
            if (stop_in_progress) {
                if (timeout_s <= 0.0 || !std::isfinite(timeout_s)) {
                    cancel_grace_wait.store(true, std::memory_order_release);
                    chat.wake_drain_waiters();
                }
                stop_cv.wait(lock, [&] { return !stop_in_progress; });
                return;
            }
            stop_in_progress = true;
        }

        gate.start_stop(&metrics);
        router.start_drain();

        if (public_server) public_server->stop_accept();
        if (admin_server) admin_server->stop_accept();

        if (timeout_s > 0.0 && std::isfinite(timeout_s)) {
            chat.wait_drained(timeout_s, &cancel_grace_wait);
        }
        cancel_all_admin_ops(CancelReason::shutdown);
        gate.set_cancelling();
        chat.cancel_all_pending(CancelReason::shutdown);
        router.cancel_all_requests(CancelReason::shutdown);

        stats_history->stop_sampler();
        log::remove_entry_sink(log_sink_id.exchange(0, std::memory_order_acq_rel));
        stats_history->close_all_sse();

        if (public_server) public_server->stop_parse_pool();
        if (admin_server) admin_server->stop_parse_pool();
        chat.stop_pools();

        if (public_server) public_server->stop_reactors();
        if (admin_server) admin_server->stop_reactors();

        chat.close();
        router.close();

        gate.set_stopped();
        {
            std::lock_guard lock(stop_mu);
            stop_in_progress = false;
            stopped = true;
        }
        stop_cv.notify_all();
    }
};

Server::Server(ModelRouter& router, ServerOptions options)
    : impl_(std::make_unique<Impl>(router, std::move(options))) {}

Server::~Server() noexcept = default;

bool Server::bind(const std::string& host, int port) { return impl_->bind(host, port); }

int Server::port() const noexcept { return impl_->public_server ? impl_->public_server->port() : 0; }

int Server::admin_port() const noexcept {
    return impl_->admin_server ? impl_->admin_server->port() : 0;
}

bool Server::listen() {
    if (!impl_->start_servers()) return false;
    impl_->gate.wait_stopped();
    return true;
}

void Server::start() { (void)impl_->start_servers(); }

void Server::set_ready(bool ready) noexcept { impl_->gate.set_ready(ready); }

void Server::start_drain(double timeout_s) noexcept { impl_->stop_and_drain(timeout_s); }

void Server::stop() noexcept { impl_->stop_and_drain(0.0); }

ServerPhase Server::phase() const noexcept { return impl_->gate.phase(); }

ServerStats Server::stats() const noexcept {
    return impl_->public_server ? impl_->public_server->stats() : ServerStats{};
}

Metrics& Server::metrics() noexcept { return impl_->metrics; }

StatsHistory& Server::stats_history() noexcept { return *impl_->stats_history; }

RateLimit& Server::rate_limit() noexcept { return impl_->rate_limit; }

const Zdr& Server::zdr() const noexcept { return impl_->chat.zdr(); }

const Caches& Server::caches() const noexcept { return impl_->chat.caches(); }

const std::string& Server::model_id() const noexcept { return impl_->chat.model_id(); }

int Server::max_model_len() const noexcept { return impl_->chat.max_model_len(); }

}  // namespace seppia::serve

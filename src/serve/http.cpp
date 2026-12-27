#include "serve/http.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/admin_ui.h"
#include "serve/auth.h"
#include "serve/i18n.h"
#include "serve/openapi.h"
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

std::string build_cors_allow_headers(std::string_view requested_headers) {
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
    const std::string_view raw = extract_query_param(query, "n");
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
    HistorySample hs{};
    hs.ts_utc = os::utc_time_iso8601_ms();
    hs.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
                   .count();
    const std::vector<ModelSnapshot> snaps = router.list();
    std::vector<int> devs;
    for (const ModelSnapshot& s : snaps) {
        if (s.state == ModelState::ready) {
            hs.running += s.queue.running;
            hs.waiting += s.queue.waiting;
        }
        for (int d : s.device_indices) {
            if (std::find(devs.begin(), devs.end(), d) == devs.end()) devs.push_back(d);
        }
        if (s.state == ModelState::ready && s.live.has_value()) {
            const LiveStats& l = *s.live;
            hs.kv_used_tokens = l.used_ctx_tokens;
            hs.kv_max_tokens = l.max_ctx_tokens;
            hs.batch_size = std::max(hs.batch_size, l.batch_size_current);
            if (l.max_ctx_tokens > 0) {
                hs.kv_l1_ratio = std::clamp(static_cast<double>(l.used_ctx_tokens) /
                                                static_cast<double>(l.max_ctx_tokens),
                                            0.0, 1.0);
            }
            if (l.parking.host.has_value() && l.parking.host->budget_bytes > 0) {
                hs.kv_l2_ratio = std::clamp(static_cast<double>(l.parking.host->used_bytes) /
                                                static_cast<double>(l.parking.host->budget_bytes),
                                            0.0, 1.0);
            }
            if (l.parking.disk.has_value() && l.parking.disk->budget_bytes > 0) {
                hs.kv_l3_ratio = std::clamp(static_cast<double>(l.parking.disk->used_bytes) /
                                                static_cast<double>(l.parking.disk->budget_bytes),
                                            0.0, 1.0);
            }
            const GenerateStats& lr = l.last_request;
            if (lr.decode_s > 0.0 && lr.generated_tokens > 1) {
                hs.decode_tok_s = static_cast<double>(lr.generated_tokens - 1) / lr.decode_s;
            }
            const int pref = std::max(0, lr.prompt_tokens - lr.reused_tokens);
            if (lr.prefill_s > 0.0 && pref > 0) {
                hs.prefill_tok_s = static_cast<double>(pref) / lr.prefill_s;
            }
            if (lr.spec_rounds > 0) {
                hs.spec_accept_rate = static_cast<double>(lr.spec_accepted_tokens) /
                                      static_cast<double>(lr.spec_rounds);
            }
        }
    }
    std::sort(devs.begin(), devs.end());
    const telemetry::Snapshot sys_snap = telemetry::sample(devs.empty() ? 0 : devs[0]);
    hs.ram_used_bytes = sys_snap.system.ram_used_bytes;
    hs.ram_total_bytes = sys_snap.system.ram_total_bytes;
    hs.cpu_pct = sys_snap.system.cpu_pct;

    if (devs.empty()) devs.push_back(0);
    for (int d : devs) {
        const telemetry::GpuMetrics gm = (d == devs[0]) ? sys_snap.gpu : telemetry::sample_gpu(d);
        hs.gpus.push_back(GpuHistorySample{
            .device_index = d,
            .vram_used_bytes = gm.vram_used_bytes,
            .vram_total_bytes = gm.vram_total_bytes,
            .util_pct = gm.util_pct,
            .mem_util_pct = gm.mem_util_pct,
            .temp_c = gm.temp_c,
            .power_w = gm.power_w,
            .throttle_mask = gm.throttle_reasons_mask,
        });
    }
    return hs;
}

}  // namespace

struct Server::Impl {
    ModelRouter& router;
    Metrics metrics;
    std::shared_ptr<StatsHistory> stats_history;
    RateLimiter rate_limiter;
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
    std::atomic<ServerPhase> phase;
    std::mutex drain_mu;
    std::condition_variable drain_cv;
    uint64_t drain_epoch = 0;
    bool shutting_down = false;
    bool shutdown_cancelling = false;
    ChatDispatcher chat;
    std::unique_ptr<Admin> admin;
    std::unique_ptr<AsyncServer> public_server;
    std::unique_ptr<AsyncServer> admin_server;
    std::string bound_public_host;
    std::mutex stop_mu;
    std::condition_variable stop_cv;
    std::atomic<bool> cancel_grace_wait{false};
    bool shutdown_in_progress = false;
    bool shutdown_done = false;
    bool started = false;
    std::atomic<log::EntrySinkId> log_sink_id{0};
    std::mutex admin_cancel_mu;
    std::vector<std::weak_ptr<std::atomic<uint8_t>>> admin_cancels;

    Impl(ModelRouter& router_in, ServerOptions options)
        : router(router_in),
          stats_history(std::make_shared<StatsHistory>(options.stats_history_capacity,
                                                       options.stats_history_interval_ms,
                                                       options.zdr)),
          rate_limiter(options.rpm_limit, options.tpm_limit),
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
          phase(options.initially_ready ? ServerPhase::ready : ServerPhase::loading),
          chat(router, metrics, options, stats_history.get(), &rate_limiter,
               [this] { notify_drain_waiters(); }) {
        if (cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
            throw std::invalid_argument("cors_origin must not contain CR, LF, or NUL");
        }
        if (configured_admin_port < 0 || configured_admin_port > 65535) {
            throw std::invalid_argument("admin_port must be in [0, 65535]");
        }
        const std::filesystem::path canon_lora = canonicalize_lora_dir(options.lora_dir);

        AdminDeps adeps{};
        adeps.router = &router;
        adeps.metrics = &metrics;
        adeps.rate_limiter = &rate_limiter;
        adeps.get_phase = [this] { return phase.load(std::memory_order_acquire); };
        adeps.enter_drain = [this] { return enter_drain(); };
        adeps.resume_from_drain = [this] { return resume_from_drain(); };
        adeps.wait_drain = [this](uint64_t ep, double t, CancelToken c) {
            return wait_drain(ep, t, c);
        };
        adeps.in_flight_count = [this] { return chat.active_requests(); };
        adeps.set_max_connections = [this](int n) {
            if (public_server) public_server->set_max_connections(n);
        };
        adeps.clear_caches = [this](std::string_view model, tier::TierMask mask, CancelToken cancel,
                                    std::optional<double> timeout_s) {
            return chat.caches().clear_all(model, mask, cancel, timeout_s);
        };
        adeps.protocol_for_job = [this](std::string_view id) { return chat.protocol_for_job(id); };
        adeps.extra_in_flight_requests = [this] { return chat.pending_in_flight_requests(); };
        adeps.cancel_extra_request = [this](std::string_view id, CancelReason r) {
            return chat.cancel_pending_request(id, r);
        };
        adeps.canonical_lora_dir = canon_lora;
        adeps.initial_limits = RuntimeLimits{
            .max_queue = router.max_queue(),
            .max_batch = std::max(1, router.active_max_batch()),
            .max_connections = std::max(1, http_opts.max_connections),
            .rpm_limit = std::max(0, options.rpm_limit),
            .tpm_limit = std::max(0, options.tpm_limit),
        };
        adeps.zdr = zdr;
        admin = std::make_unique<Admin>(std::move(adeps));

        auto make_server = [&](bool is_admin_listener) {
            AsyncServerOptions srv_http = http_opts;
            srv_http.on_reject = [this](int status) {
                metrics.record_rejection(status, reject_reason_for_reactor_status(status));
            };
            return std::make_unique<AsyncServer>(
                std::move(srv_http),
                [this, is_admin_listener](const HttpRequest& req) {
                    return is_fast_route(req, is_admin_listener);
                },
                [this, is_admin_listener](const HttpRequest& req) {
                    return handle_fast(req, is_admin_listener);
                },
                [this, is_admin_listener](HttpRequest req, AsyncResponseHandle handle) {
                    handle_async(std::move(req), std::move(handle), is_admin_listener);
                });
        };
        public_server = make_server(false);
        if (has_admin_listener) admin_server = make_server(true);
    }

    ~Impl() noexcept { shutdown_drain(0.0); }

    void register_admin_cancel(const std::shared_ptr<std::atomic<uint8_t>>& token) {
        std::lock_guard lk(admin_cancel_mu);
        admin_cancels.erase(
            std::remove_if(admin_cancels.begin(), admin_cancels.end(),
                           [](const auto& w) { return w.expired(); }),
            admin_cancels.end());
        admin_cancels.push_back(token);
    }

    void cancel_all_admin_ops(CancelReason reason) noexcept {
        std::vector<std::shared_ptr<std::atomic<uint8_t>>> live;
        {
            std::lock_guard lk(admin_cancel_mu);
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

    void notify_drain_waiters() noexcept {
        std::lock_guard lk(drain_mu);
        drain_cv.notify_all();
    }

    uint64_t enter_drain() noexcept {
        std::lock_guard lk(drain_mu);
        const ServerPhase cur = phase.load(std::memory_order_acquire);
        if (cur == ServerPhase::ready) {
            phase.store(ServerPhase::draining, std::memory_order_release);
            metrics.set_draining(true);
            ++drain_epoch;
            drain_cv.notify_all();
        }
        return drain_epoch;
    }

    bool resume_from_drain() noexcept {
        std::lock_guard lk(drain_mu);
        if (shutting_down) return false;
        const ServerPhase cur = phase.load(std::memory_order_acquire);
        if (cur != ServerPhase::draining) return false;
        phase.store(ServerPhase::ready, std::memory_order_release);
        metrics.set_draining(false);
        ++drain_epoch;
        drain_cv.notify_all();
        return true;
    }

    bool wait_drain(uint64_t expected_epoch, double timeout_s, CancelToken cancel) noexcept {
        if (!std::isfinite(timeout_s) || timeout_s <= 0.0) return chat.active_requests() > 0;
        std::unique_lock lk(drain_mu);
        const auto deadline = Clock::now() + clamp_timeout_duration(timeout_s);
        drain_cv.wait_until(lk, deadline, [&] {
            return chat.active_requests() <= 0 || drain_epoch != expected_epoch ||
                   shutdown_cancelling || cancel.is_requested() ||
                   phase.load(std::memory_order_acquire) == ServerPhase::stopped;
        });
        return chat.active_requests() > 0 && drain_epoch == expected_epoch &&
               !shutdown_cancelling && !cancel.is_requested() &&
               phase.load(std::memory_order_acquire) == ServerPhase::draining;
    }

    bool is_fast_route(const HttpRequest& req, bool is_admin_listener) const noexcept {
        if (req.method == "OPTIONS") return true;
        const RouteMatch matched = match_route(req.path, has_admin_listener, is_admin_listener);
        if (!matched.route) {
            return req.method == "GET" || (!is_admin_listener && req.method == "HEAD");
        }
        return route_is_fast(*matched.route, req.method, is_admin_listener);
    }

    void append_listener_headers(std::vector<std::pair<std::string, std::string>>& hdrs,
                                 bool is_admin_listener) const {
        if (is_admin_listener) {
            hdrs.emplace_back("X-Frame-Options", "DENY");
            hdrs.emplace_back("Content-Security-Policy", "frame-ancestors 'none'");
        } else if (!cors_origin.empty()) {
            hdrs.emplace_back("Access-Control-Allow-Origin", cors_origin);
        }
    }

    std::vector<std::pair<std::string, std::string>> base_headers(
        const std::string& req_id, const TraceContext& trace, bool is_admin_listener) const {
        std::vector<std::pair<std::string, std::string>> hdrs;
        hdrs.emplace_back("X-Request-Id", req_id);
        hdrs.emplace_back("traceparent", format_traceparent(trace));
        append_listener_headers(hdrs, is_admin_listener);
        return hdrs;
    }

    HttpResponse make_not_found(const HttpRequest& req, bool is_admin_listener,
                                std::vector<std::pair<std::string, std::string>> hdrs = {}) {
        metrics.record_rejection(404, RejectReason::not_found);
        if (hdrs.empty() && is_admin_listener) append_listener_headers(hdrs, true);
        return make_json_response(404, error_body(404, "no route for " + req.method + " " + req.path),
                                  std::move(hdrs));
    }

    bool prepare_request(const HttpRequest& req, const RouteSpec* matched_route,
                         bool is_admin_listener, std::string& req_id, TraceContext& trace,
                         std::vector<std::pair<std::string, std::string>>& hdrs,
                         HttpResponse& reject_out, std::string& presented_key_out) {
        const ApiProtocol proto =
            matched_route ? matched_route->protocol : route_protocol_for_path(req.path);
        trace = parse_or_create_traceparent(req.header("traceparent"));
        bool invalid_crlf = false;
        req_id = resolve_request_id(req.header("X-Request-Id"), invalid_crlf);
        if (invalid_crlf) {
            metrics.record_rejection(400, RejectReason::bad_request);
            hdrs.clear();
            append_listener_headers(hdrs, is_admin_listener);
            reject_out = make_json_response(
                400, protocol_error_body(proto, 400, "invalid X-Request-Id header", "X-Request-Id"),
                hdrs);
            return false;
        }
        hdrs = base_headers(req_id, trace, is_admin_listener);
        auto reject_with = [&](int code, RejectReason reason, std::string_view msg,
                               bool auth_hdr = false) {
            metrics.record_rejection(code, reason);
            if (auth_hdr) hdrs.emplace_back("WWW-Authenticate", "Bearer");
            const Json err_json = is_admin_listener ? error_body(code, msg)
                                                    : protocol_error_body(proto, code, msg);
            reject_out = make_json_response(code, err_json, hdrs);
            return false;
        };

        if (is_admin_listener) {
            if (req.method == "OPTIONS") {
                return reject_with(403, RejectReason::forbidden, "admin CORS disabled");
            }
            if (is_loopback_host(admin_host) && !is_loopback_host_header(req.header("Host"))) {
                return reject_with(403, RejectReason::forbidden,
                                   "invalid Host header for loopback admin");
            }
            if (!is_same_origin_or_absent(req.header("Origin"), req.header("Host"))) {
                return reject_with(403, RejectReason::forbidden, "cross-origin request blocked");
            }
            if (has_forbidden_query_key(req.query)) {
                return reject_with(401, RejectReason::unauthorized,
                                   "API keys in query string are forbidden", true);
            }
            presented_key_out = std::string(presented_admin_key(
                req.header("X-Admin-Key"), req.header("X-API-Key"), req.header("Authorization")));
            const bool needs_key = matched_route != nullptr && route_needs_key(*matched_route);
            if (!admin_api_key.empty() && needs_key &&
                !keys_match(presented_key_out, admin_api_key)) {
                return reject_with(401, RejectReason::unauthorized,
                                   "missing or invalid admin API key", true);
            }
            return true;
        }

        presented_key_out =
            std::string(presented_key(req.header("x-api-key"), req.header("Authorization")));
        if (req.method == "OPTIONS") return true;
        const bool needs_key = matched_route != nullptr && route_needs_key(*matched_route);
        if (needs_key && has_forbidden_query_key(req.query)) {
            return reject_with(401, RejectReason::unauthorized,
                               "API keys in query string are forbidden", true);
        }
        if (!api_key.empty() && needs_key && !keys_match(presented_key_out, api_key)) {
            return reject_with(401, RejectReason::unauthorized, "missing or invalid API key", true);
        }
        return true;
    }

    HttpResponse handle_options(const HttpRequest& req, const RouteSpec* matched_route,
                                std::vector<std::pair<std::string, std::string>> hdrs) const {
        HttpResponse res;
        res.headers = std::move(hdrs);
        if (cors_origin.empty()) {
            res.status = 405;
            if (matched_route != nullptr) {
                res.set_header("Allow", std::string(allow_header_for(*matched_route, false, false)));
            }
            const ApiProtocol proto =
                matched_route ? matched_route->protocol : route_protocol_for_path(req.path);
            res.body = dump(protocol_error_body(proto, 405, "CORS preflight disabled"));
            return res;
        }
        res.status = 204;
        res.set_header("Access-Control-Allow-Origin", cors_origin);
        res.set_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers",
                       build_cors_allow_headers(req.header("Access-Control-Request-Headers")));
        res.set_header("Access-Control-Max-Age", "86400");
        return res;
    }

    HttpResponse serve_html(const HttpRequest& req, std::string_view tmpl, bool read_only,
                            std::vector<std::pair<std::string, std::string>> hdrs) const {
        const std::string_view q_lang = extract_query_param(req.query, "lang");
        const std::string_view matched_query = match_locale(q_lang);
        const std::string_view loc = resolve_locale(q_lang, req.header("Cookie"),
                                                    req.header("Accept-Language"), default_lang);
        HttpResponse res;
        res.status = 200;
        res.content_type = "text/html; charset=utf-8";
        res.headers = std::move(hdrs);
        res.set_header("Cache-Control", "no-cache");
        if (!matched_query.empty()) {
            res.set_header("Set-Cookie",
                           "seppia_lang=" + std::string(matched_query) + "; Path=/; SameSite=Lax");
        }
        res.body = render_localized_html(tmpl, loc, read_only);
        return res;
    }

    HttpResponse handle_fast(const HttpRequest& req, bool is_admin_listener) {
        const bool is_head = (!is_admin_listener && req.method == "HEAD");
        auto finalize_fast = [is_head](HttpResponse res) -> HttpResponse {
            if (is_head && res.status != 204) {
                res.set_header("Content-Length", std::to_string(res.body.size()));
                res.body.clear();
            }
            return res;
        };
        const RouteMatch matched = match_route(req.path, has_admin_listener, is_admin_listener);
        if (req.method != "OPTIONS" && !matched.route) {
            return finalize_fast(make_not_found(req, is_admin_listener));
        }
        std::string req_id;
        std::string presented;
        TraceContext trace{};
        std::vector<std::pair<std::string, std::string>> hdrs;
        HttpResponse reject;
        if (!prepare_request(req, matched.route, is_admin_listener, req_id, trace, hdrs, reject,
                             presented)) {
            return finalize_fast(std::move(reject));
        }
        if (req.method == "OPTIONS") return handle_options(req, matched.route, std::move(hdrs));

        const ServerPhase cur_phase = phase.load(std::memory_order_acquire);
        const bool is_draining =
            (cur_phase == ServerPhase::draining || cur_phase == ServerPhase::stopped);
        const bool any_unhealthy = router.has_unhealthy_model();
        const bool all_failed = router.all_models_failed();
        const int ready_models = router.ready_count();
        const bool is_ready = cur_phase == ServerPhase::ready && !any_unhealthy &&
                              (ready_models > 0 || (lazy_models && !all_failed));

        switch (matched.route->id) {
            case RouteId::livez:
                return finalize_fast(make_json_response(
                    200, Json{{"status", "ok"}, {"alive", true}}, std::move(hdrs)));
            case RouteId::ready:
            case RouteId::readyz: {
                if (!is_ready) hdrs.emplace_back("Retry-After", "2");
                const char* st = is_ready        ? "ok"
                                 : is_draining   ? "draining"
                                 : any_unhealthy ? "unhealthy"
                                 : all_failed    ? "load_failed"
                                                 : "loading";
                return finalize_fast(make_json_response(
                    is_ready ? 200 : 503,
                    Json{{"status", st}, {"ready", is_ready}, {"models_ready", ready_models}},
                    std::move(hdrs)));
            }
            case RouteId::health:
                return finalize_fast(make_json_response(
                    200, chat.health_json(is_ready, is_draining), std::move(hdrs)));
            case RouteId::openapi: {
                HttpResponse res;
                res.status = 200;
                res.content_type = "application/json; charset=utf-8";
                res.headers = std::move(hdrs);
                res.body = openapi_spec_json();
                return finalize_fast(std::move(res));
            }
            case RouteId::metrics: {
                HttpResponse res;
                res.status = 200;
                res.content_type = "text/plain; version=0.0.4; charset=utf-8";
                res.headers = std::move(hdrs);
                res.body = metrics.render_prometheus(&router);
                return finalize_fast(std::move(res));
            }
            case RouteId::web_ui_root:
            case RouteId::web_ui_index:
                return finalize_fast(serve_html(req, k_web_ui_html, false, std::move(hdrs)));
            case RouteId::hud:
                return finalize_fast(
                    serve_html(req, k_admin_ui_html, !is_admin_listener, std::move(hdrs)));
            case RouteId::admin_ui:
                return finalize_fast(serve_html(req, k_admin_ui_html, false, std::move(hdrs)));
            case RouteId::models_list_v1:
            case RouteId::models_list_legacy:
                return finalize_fast(
                    make_json_response(200, chat.models_list_json(), std::move(hdrs)));
            case RouteId::model_card_v1:
            case RouteId::model_card_legacy: {
                if (auto card = chat.model_card_by_id(matched.param)) {
                    return finalize_fast(make_json_response(200, *card, std::move(hdrs)));
                }
                metrics.record_rejection(404, RejectReason::unknown_model);
                return finalize_fast(make_json_response(
                    404, error_body(404, "model not found: " + std::string(matched.param), "model"),
                    std::move(hdrs)));
            }
            case RouteId::stats:
                return finalize_fast(
                    make_json_response(200, chat.live_stats_json(), std::move(hdrs)));
            case RouteId::stats_history:
                return finalize_fast(make_json_response(
                    200, stats_history->history_json(&metrics), std::move(hdrs)));
            case RouteId::logs: {
                Json arr = Json::array();
                if (!(chat.is_zdr() && matched.route->zdr_redacts_body)) {
                    for (const log::Entry& e : log::recent(200)) {
                        arr.push_back(Json{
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
                    make_json_response(200, Json{{"logs", std::move(arr)}}, std::move(hdrs)));
            }
            case RouteId::admin_requests:
            case RouteId::admin_limits:
            case RouteId::admin_request_cancel:
                return admin->handle(req, std::move(hdrs));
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
        return finalize_fast(make_not_found(req, is_admin_listener, std::move(hdrs)));
    }

    void handle_async(HttpRequest req, AsyncResponseHandle handle, bool is_admin_listener) {
        const RouteMatch matched = match_route(req.path, has_admin_listener, is_admin_listener);
        if (!matched.route) {
            handle.send(make_not_found(req, is_admin_listener));
            return;
        }
        const RouteSpec& route = *matched.route;
        std::string req_id;
        std::string presented;
        TraceContext trace{};
        std::vector<std::pair<std::string, std::string>> hdrs;
        HttpResponse reject;
        if (!prepare_request(req, &route, is_admin_listener, req_id, trace, hdrs, reject,
                             presented)) {
            handle.send(std::move(reject));
            return;
        }

        if (is_admin_listener) {
            if (route.id == RouteId::admin_events && req.method == "GET") {
                const int max_ev = parse_sse_limit(req.query);
                if (!stats_history->attach_sse(handle, std::move(hdrs), max_ev)) {
                    metrics.record_rejection(503, RejectReason::server_busy);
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
                notify_drain_waiters();
            });
            handle.send(admin->handle(req, std::move(hdrs), CancelToken{cancel_reason.get()}));
            return;
        }

        if (!route_allows_method(route, req.method, false)) {
            metrics.record_rejection(405, RejectReason::bad_request);
            hdrs.emplace_back("Allow",
                              std::string(allow_header_for(route, false, !cors_origin.empty())));
            handle.send(make_json_response(
                405,
                protocol_error_body(route.protocol, 405, "method not allowed for " + req.path),
                std::move(hdrs)));
            return;
        }

        if (!route.allow_during_drain) {
            const ServerPhase cur_phase = phase.load(std::memory_order_acquire);
            if (cur_phase == ServerPhase::draining || cur_phase == ServerPhase::stopped) {
                metrics.record_rejection(503, RejectReason::draining);
                hdrs.emplace_back("Retry-After", "2");
                handle.send(make_json_response(
                    503, protocol_error_body(route.protocol, 503, "server is draining"),
                    std::move(hdrs)));
                return;
            }
            if (cur_phase == ServerPhase::loading) {
                metrics.record_rejection(503, RejectReason::server_busy);
                hdrs.emplace_back("Retry-After", "2");
                handle.send(make_json_response(
                    503, protocol_error_body(route.protocol, 503, "server is loading models"),
                    std::move(hdrs)));
                return;
            }
        }

        switch (route.id) {
            case RouteId::messages_count_tokens:
                chat.handle_count_tokens(std::move(req), std::move(handle), std::move(hdrs),
                                         presented);
                return;
            case RouteId::chat_completions:
            case RouteId::completions:
            case RouteId::responses:
            case RouteId::messages:
                chat.handle_protocol(std::move(req), std::move(handle), route.protocol,
                                     std::move(req_id), trace, std::move(hdrs), presented);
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
        handle.send(make_not_found(req, is_admin_listener, std::move(hdrs)));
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
        std::lock_guard lk(stop_mu);
        if (shutdown_in_progress || shutdown_done ||
            phase.load(std::memory_order_acquire) == ServerPhase::stopped) {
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

    void shutdown_drain(double timeout_s) noexcept {
        {
            std::unique_lock lk(stop_mu);
            if (shutdown_done) return;
            if (shutdown_in_progress) {
                if (timeout_s <= 0.0 || !std::isfinite(timeout_s)) {
                    cancel_grace_wait.store(true, std::memory_order_release);
                    chat.wake_drain_waiters();
                }
                stop_cv.wait(lk, [&] { return !shutdown_in_progress; });
                return;
            }
            shutdown_in_progress = true;
        }

        {
            std::lock_guard dlk(drain_mu);
            shutting_down = true;
            phase.store(ServerPhase::draining, std::memory_order_release);
            metrics.set_draining(true);
            ++drain_epoch;
            drain_cv.notify_all();
        }
        router.begin_drain();

        if (public_server) public_server->stop_accept();
        if (admin_server) admin_server->stop_accept();

        if (timeout_s > 0.0 && std::isfinite(timeout_s)) {
            chat.wait_drained(timeout_s, &cancel_grace_wait);
        }
        cancel_all_admin_ops(CancelReason::shutdown);
        {
            std::lock_guard dlk(drain_mu);
            shutdown_cancelling = true;
            ++drain_epoch;
            drain_cv.notify_all();
        }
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

        {
            std::lock_guard dlk(drain_mu);
            phase.store(ServerPhase::stopped, std::memory_order_release);
            ++drain_epoch;
            drain_cv.notify_all();
        }
        {
            std::lock_guard lk(stop_mu);
            shutdown_in_progress = false;
            shutdown_done = true;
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
    std::unique_lock lk(impl_->drain_mu);
    impl_->drain_cv.wait(lk, [&] {
        return impl_->phase.load(std::memory_order_acquire) == ServerPhase::stopped;
    });
    return true;
}

void Server::start() { (void)impl_->start_servers(); }

void Server::set_ready(bool ready) noexcept {
    std::lock_guard dlk(impl_->drain_mu);
    const ServerPhase cur = impl_->phase.load(std::memory_order_acquire);
    if (cur == ServerPhase::draining || cur == ServerPhase::stopped) return;
    impl_->phase.store(ready ? ServerPhase::ready : ServerPhase::loading,
                       std::memory_order_release);
}

void Server::begin_drain(double timeout_s) noexcept { impl_->shutdown_drain(timeout_s); }

void Server::stop() noexcept { impl_->shutdown_drain(0.0); }

ServerPhase Server::phase() const noexcept {
    return impl_->phase.load(std::memory_order_acquire);
}

ServerStats Server::stats() const noexcept {
    return impl_->public_server ? impl_->public_server->stats() : ServerStats{};
}

Metrics& Server::metrics() noexcept { return impl_->metrics; }

StatsHistory& Server::stats_history() noexcept { return *impl_->stats_history; }

RateLimiter& Server::rate_limiter() noexcept { return impl_->rate_limiter; }

const Zdr& Server::zdr() const noexcept { return impl_->chat.zdr(); }

const Caches& Server::caches() const noexcept { return impl_->chat.caches(); }

const std::string& Server::model_id() const noexcept { return impl_->chat.model_id(); }

int Server::max_model_len() const noexcept { return impl_->chat.max_model_len(); }

}  // namespace seppia::serve

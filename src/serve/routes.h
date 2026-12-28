#pragma once

#include "serve/protocol.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

namespace seppia::serve {

inline constexpr std::size_t k_admin_route_max_body_bytes = 65536;
inline constexpr std::size_t k_inference_route_max_body_bytes = std::size_t{32} << 20;

enum class RouteId : uint8_t {
    livez = 0,
    ready,
    readyz,
    health,
    openapi,
    web_ui_root,
    web_ui_index,
    hud,
    admin_ui,
    models_list_v1,
    models_list_legacy,
    model_card_v1,
    model_card_legacy,
    chat_completions,
    completions,
    responses,
    messages,
    messages_count_tokens,
    stats,
    stats_history,
    logs,
    metrics,
    admin_events,
    admin_requests,
    admin_request_cancel,
    admin_drain,
    admin_resume,
    admin_cache_flush,
    admin_cache_park,
    admin_models_load,
    admin_models_unload,
    admin_models_sleep,
    admin_models_wake,
    admin_lora_load,
    admin_lora_unload,
    admin_limits,
};

inline constexpr std::size_t k_route_count = static_cast<std::size_t>(RouteId::admin_limits) + 1;

enum class PathMatch : uint8_t {
    exact = 0,
    model_card_id,
    admin_request_cancel,
};

using MethodMask = uint8_t;
inline constexpr MethodMask k_method_get = 1u << 0;
inline constexpr MethodMask k_method_head = 1u << 1;
inline constexpr MethodMask k_method_post = 1u << 2;
inline constexpr MethodMask k_method_patch = 1u << 3;
inline constexpr MethodMask k_method_options = 1u << 4;

using ListenerMask = uint8_t;
inline constexpr ListenerMask k_public_mode_a = 1u << 0;
inline constexpr ListenerMask k_public_mode_b = 1u << 1;
inline constexpr ListenerMask k_admin_mode_b = 1u << 2;

enum class AuthMode : uint8_t {
    none = 0,
    public_key,
    admin_key,
};

enum class ExecLane : uint8_t {
    fast = 0,
    fast_get_async_mut,
    async_chat,
    async_admin,
    async_sse,
};

struct RouteSpec {
    RouteId id = RouteId::livez;
    std::string_view pattern;
    PathMatch match = PathMatch::exact;
    MethodMask methods = 0;
    ListenerMask listeners = 0;
    AuthMode auth = AuthMode::none;
    ExecLane lane = ExecLane::fast;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    std::size_t max_body_bytes = 0;
    bool allow_during_drain = true;
    bool zdr_redacts_body = false;
    bool in_openapi = true;
};

static_assert(std::is_trivially_copyable_v<RouteSpec>);

inline constexpr ListenerMask k_public_only = k_public_mode_a | k_public_mode_b;
inline constexpr ListenerMask k_public_and_admin = k_public_mode_a | k_public_mode_b | k_admin_mode_b;
inline constexpr ListenerMask k_mode_a_and_admin = k_public_mode_a | k_admin_mode_b;

inline constexpr std::array<RouteSpec, k_route_count> k_http_routes{{
    {RouteId::livez, "/livez", PathMatch::exact, k_method_get, k_public_only, AuthMode::none,
     ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::ready, "/ready", PathMatch::exact, k_method_get, k_public_only, AuthMode::none,
     ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::readyz, "/readyz", PathMatch::exact, k_method_get, k_public_only, AuthMode::none,
     ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::health, "/health", PathMatch::exact, k_method_get, k_public_only, AuthMode::none,
     ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::openapi, "/openapi.json", PathMatch::exact, k_method_get, k_public_only,
     AuthMode::none, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::web_ui_root, "/", PathMatch::exact, k_method_get, k_public_only, AuthMode::none,
     ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::web_ui_index, "/index.html", PathMatch::exact, k_method_get, k_public_only,
     AuthMode::none, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::hud, "/hud", PathMatch::exact, k_method_get, k_mode_a_and_admin, AuthMode::none,
     ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::admin_ui, "/admin", PathMatch::exact, k_method_get, k_admin_mode_b, AuthMode::none,
     ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::models_list_v1, "/v1/models", PathMatch::exact, k_method_get, k_public_and_admin,
     AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::models_list_legacy, "/models", PathMatch::exact, k_method_get, k_public_and_admin,
     AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, false},
    {RouteId::model_card_v1, "/v1/models/{model_id}", PathMatch::model_card_id, k_method_get,
     k_public_only, AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0, true,
     false, true},
    {RouteId::model_card_legacy, "/models/{model_id}", PathMatch::model_card_id, k_method_get,
     k_public_only, AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0, true,
     false, false},
    {RouteId::chat_completions, "/v1/chat/completions", PathMatch::exact, k_method_post,
     k_public_only, AuthMode::public_key, ExecLane::async_chat, ApiProtocol::chat_completions,
     k_inference_route_max_body_bytes, false, true, true},
    {RouteId::completions, "/v1/completions", PathMatch::exact, k_method_post, k_public_only,
     AuthMode::public_key, ExecLane::async_chat, ApiProtocol::legacy_completions,
     k_inference_route_max_body_bytes, false, true, true},
    {RouteId::responses, "/v1/responses", PathMatch::exact, k_method_post, k_public_only,
     AuthMode::public_key, ExecLane::async_chat, ApiProtocol::openai_responses,
     k_inference_route_max_body_bytes, false, true, true},
    {RouteId::messages, "/v1/messages", PathMatch::exact, k_method_post, k_public_only,
     AuthMode::public_key, ExecLane::async_chat, ApiProtocol::anthropic_messages,
     k_inference_route_max_body_bytes, false, true, true},
    {RouteId::messages_count_tokens, "/v1/messages/count_tokens", PathMatch::exact, k_method_post,
     k_public_only, AuthMode::public_key, ExecLane::async_chat, ApiProtocol::anthropic_messages,
     k_inference_route_max_body_bytes, false, true, true},
    {RouteId::stats, "/v1/stats", PathMatch::exact, k_method_get, k_public_and_admin,
     AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::stats_history, "/v1/stats/history", PathMatch::exact, k_method_get,
     k_mode_a_and_admin, AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0,
     true, true, true},
    {RouteId::logs, "/v1/logs", PathMatch::exact, k_method_get, k_mode_a_and_admin,
     AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0, true, true, true},
    {RouteId::metrics, "/metrics", PathMatch::exact, k_method_get, k_mode_a_and_admin,
     AuthMode::public_key, ExecLane::fast, ApiProtocol::chat_completions, 0, true, false, true},
    {RouteId::admin_events, "/admin/events", PathMatch::exact, k_method_get, k_admin_mode_b,
     AuthMode::admin_key, ExecLane::async_sse, ApiProtocol::chat_completions, 0, true, true, true},
    {RouteId::admin_requests, "/admin/requests", PathMatch::exact, k_method_get, k_admin_mode_b,
     AuthMode::admin_key, ExecLane::fast, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, false, true},
    {RouteId::admin_request_cancel, "/admin/requests/{request_id}/cancel",
     PathMatch::admin_request_cancel, k_method_post, k_admin_mode_b, AuthMode::admin_key,
     ExecLane::fast, ApiProtocol::chat_completions, k_admin_route_max_body_bytes, true, false,
     true},
    {RouteId::admin_drain, "/admin/drain", PathMatch::exact, k_method_post, k_admin_mode_b,
     AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_resume, "/admin/resume", PathMatch::exact, k_method_post, k_admin_mode_b,
     AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, false, true},
    {RouteId::admin_cache_flush, "/admin/cache/flush", PathMatch::exact, k_method_post,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_cache_park, "/admin/cache/park", PathMatch::exact, k_method_post,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_models_load, "/admin/models/load", PathMatch::exact, k_method_post,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_models_unload, "/admin/models/unload", PathMatch::exact, k_method_post,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_models_sleep, "/admin/models/sleep", PathMatch::exact, k_method_post,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_models_wake, "/admin/models/wake", PathMatch::exact, k_method_post,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_lora_load, "/admin/lora/load", PathMatch::exact, k_method_post, k_admin_mode_b,
     AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_lora_unload, "/admin/lora/unload", PathMatch::exact, k_method_post,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::async_admin, ApiProtocol::chat_completions,
     k_admin_route_max_body_bytes, true, true, true},
    {RouteId::admin_limits, "/admin/limits", PathMatch::exact, k_method_get | k_method_patch,
     k_admin_mode_b, AuthMode::admin_key, ExecLane::fast_get_async_mut,
     ApiProtocol::chat_completions, k_admin_route_max_body_bytes, true, true, true},
}};

namespace detail {

constexpr bool validate_http_routes() noexcept {
    for (std::size_t i = 0; i < k_http_routes.size(); ++i) {
        const RouteSpec& r = k_http_routes[i];
        if (static_cast<std::size_t>(r.id) != i) return false;
        if (r.pattern.empty() || r.pattern.front() != '/') return false;
        if (r.methods == 0 || r.listeners == 0) return false;
    }
    return true;
}

}  // namespace detail

static_assert(detail::validate_http_routes());

constexpr ListenerMask listener_mask_for(bool has_admin_listener, bool is_admin_listener) noexcept {
    if (!has_admin_listener) return k_public_mode_a;
    return is_admin_listener ? k_admin_mode_b : k_public_mode_b;
}

constexpr MethodMask method_mask_of(std::string_view method) noexcept {
    if (method == "GET") return k_method_get;
    if (method == "HEAD") return k_method_head;
    if (method == "POST") return k_method_post;
    if (method == "PATCH") return k_method_patch;
    if (method == "OPTIONS") return k_method_options;
    return 0;
}

constexpr std::optional<std::string_view> match_route_path(const RouteSpec& spec,
                                                           std::string_view path) noexcept {
    switch (spec.match) {
        case PathMatch::exact:
            return path == spec.pattern ? std::optional<std::string_view>{std::string_view{}}
                                        : std::nullopt;
        case PathMatch::model_card_id: {
            const std::size_t brace = spec.pattern.find('{');
            const std::string_view prefix = spec.pattern.substr(0, brace);
            if (!path.starts_with(prefix)) return std::nullopt;
            const std::string_view id = path.substr(prefix.size());
            if (id.empty() || id == "load" || id == "unload") return std::nullopt;
            return id;
        }
        case PathMatch::admin_request_cancel: {
            const std::size_t open = spec.pattern.find('{');
            const std::size_t close = spec.pattern.find('}');
            const std::string_view prefix = spec.pattern.substr(0, open);
            const std::string_view suffix = spec.pattern.substr(close + 1);
            if (!path.starts_with(prefix) || !path.ends_with(suffix)) return std::nullopt;
            if (path.size() <= prefix.size() + suffix.size()) return std::nullopt;
            return path.substr(prefix.size(), path.size() - prefix.size() - suffix.size());
        }
    }
    return std::nullopt;
}

struct RouteMatch {
    const RouteSpec* route = nullptr;
    std::string_view param;
};

constexpr RouteMatch match_route(std::string_view path, bool has_admin_listener,
                                 bool is_admin_listener) noexcept {
    const ListenerMask mask = listener_mask_for(has_admin_listener, is_admin_listener);
    for (const RouteSpec& spec : k_http_routes) {
        if ((spec.listeners & mask) == 0) continue;
        if (const auto param = match_route_path(spec, path); param.has_value()) {
            return RouteMatch{&spec, *param};
        }
    }
    return {};
}

constexpr RouteMatch match_route_any(std::string_view path) noexcept {
    for (const RouteSpec& spec : k_http_routes) {
        if (const auto param = match_route_path(spec, path); param.has_value()) {
            return RouteMatch{&spec, *param};
        }
    }
    return {};
}

constexpr bool route_needs_key(const RouteSpec& route) noexcept {
    return route.auth != AuthMode::none;
}

constexpr bool route_allows_method(const RouteSpec& route, std::string_view method,
                                   bool is_admin_listener) noexcept {
    const MethodMask bit = method_mask_of(method);
    if (bit == 0) return false;
    if (bit == k_method_head) {
        return !is_admin_listener && (route.methods & k_method_get) != 0;
    }
    if (bit == k_method_options) {
        return !is_admin_listener;
    }
    return (route.methods & bit) != 0;
}

constexpr bool route_is_fast(const RouteSpec& route, std::string_view method,
                             bool is_admin_listener) noexcept {
    if (!route_allows_method(route, method, is_admin_listener)) return false;
    switch (route.lane) {
        case ExecLane::fast:
            return true;
        case ExecLane::fast_get_async_mut:
            return method == "GET";
        case ExecLane::async_chat:
        case ExecLane::async_admin:
        case ExecLane::async_sse:
            return false;
    }
    return false;
}

constexpr std::string_view allow_header_for(const RouteSpec& route, bool is_admin_listener,
                                            bool cors_enabled) noexcept {
    if (is_admin_listener) {
        if (route.methods == (k_method_get | k_method_patch)) return "GET, PATCH";
        if (route.methods == k_method_post) return "POST";
        return "GET";
    }
    if ((route.methods & k_method_post) != 0) {
        return cors_enabled ? "POST, OPTIONS" : "POST";
    }
    return cors_enabled ? "GET, HEAD, OPTIONS" : "GET, HEAD";
}

constexpr ApiProtocol route_protocol_for_path(std::string_view path) noexcept {
    const RouteMatch m = match_route_any(path);
    return m.route ? m.route->protocol : ApiProtocol::chat_completions;
}

const std::string& openapi_spec_json();

}  // namespace seppia::serve

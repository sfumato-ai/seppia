#include "serve/admin.h"

#include "core/log.h"
#include "core/os.h"
#include "core/json.h"
#include "serve/chat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace seppia::serve {
namespace {

constexpr std::size_t k_max_safetensors_header_bytes = std::size_t{64} << 20;
constexpr uint64_t k_max_adapter_config_bytes = uint64_t{1} << 20;
constexpr std::size_t k_max_stacked_adapters = 4;

int64_t steady_now_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool is_path_within(const std::filesystem::path& base, const std::filesystem::path& target) {
    auto bit = base.begin();
    auto tit = target.begin();
    for (; bit != base.end(); ++bit, ++tit) {
        if (tit == target.end() || *bit != *tit) return false;
    }
    return true;
}

int retry_after_seconds(double deficit, int limit_per_min) noexcept {
    if (!std::isfinite(deficit) || deficit <= 0.0 || limit_per_min <= 0) return 1;
    const double rate_s = static_cast<double>(limit_per_min) / 60.0;
    const double raw = std::ceil(deficit / std::max(rate_s, 1e-9));
    if (!std::isfinite(raw) || raw >= static_cast<double>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return std::max(1, static_cast<int>(raw));
}

bool validate_adapter_config_in_jail(const std::filesystem::path& canonical_lora_dir,
                                     const std::filesystem::path& parent_dir, int& http_status_out,
                                     std::string& error_out) {
    const std::filesystem::path config_path = parent_dir / "adapter_config.json";
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::symlink_status(config_path, ec);
    if (ec || st.type() == std::filesystem::file_type::not_found) return true;
    if (st.type() == std::filesystem::file_type::symlink) {
        http_status_out = 403;
        error_out = "adapter_config.json symlink escapes --lora-dir jail";
        return false;
    }
    const std::filesystem::path config_canon = std::filesystem::canonical(config_path, ec);
    if (ec || !is_path_within(canonical_lora_dir, config_canon) ||
        !std::filesystem::is_regular_file(config_canon, ec)) {
        http_status_out = 403;
        error_out = "adapter_config.json escapes --lora-dir jail";
        return false;
    }
    const uint64_t fsize = std::filesystem::file_size(config_canon, ec);
    if (ec || fsize > k_max_adapter_config_bytes) {
        http_status_out = 400;
        error_out = "adapter_config.json exceeds 1 MiB limit";
        return false;
    }
    std::string raw;
    try {
        raw = os::read_text(config_canon);
    } catch (...) {
        http_status_out = 400;
        error_out = "cannot read adapter_config.json";
        return false;
    }
    if (raw.size() > k_max_adapter_config_bytes || !parse::check_json_depth(raw, 32)) {
        http_status_out = 400;
        error_out = "adapter_config.json exceeds size or nesting limit";
        return false;
    }
    try {
        const auto parsed =
            parse::json_checked<nlohmann::json>(raw, 32, k_max_adapter_config_bytes);
        if (!parsed.is_object()) {
            http_status_out = 400;
            error_out = "adapter_config.json must be a JSON object";
            return false;
        }
    } catch (...) {
        http_status_out = 400;
        error_out = "invalid adapter_config.json";
        return false;
    }
    return true;
}

bool parse_optional_timeout_s(const Json& body, std::optional<double>& out, std::string& err) {
    const Json* t = find_non_null(body, "timeout_s");
    if (!t) return true;
    if (!t->is_number() || t->is_boolean()) {
        err = "'timeout_s' must be a number";
        return false;
    }
    const double v = t->get<double>();
    if (!std::isfinite(v) || v < 0.0 || v > 300.0) {
        err = "'timeout_s' must be in [0, 300]";
        return false;
    }
    out = v;
    return true;
}

std::string sanitize_admin_router_detail(const RouterStatus& r, bool zdr,
                                         std::string_view fallback_msg) {
    if (!zdr) return r.detail;
    if (r.error == RouterError::load_failed) return std::string(fallback_msg);
    return log::sanitize_error_for_log(r.detail);
}

bool has_safetensors_ext(const std::filesystem::path& p) {
    return parse::iequals_ascii(os::path_utf8(p.extension()), ".safetensors");
}

bool has_gguf_ext(const std::filesystem::path& p) {
    return parse::iequals_ascii(os::path_utf8(p.extension()), ".gguf");
}

bool validate_gguf_header(const std::filesystem::path& path, std::string& error_out) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize < 24) {
        error_out = "invalid gguf file: file too small";
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        error_out = "cannot open gguf file";
        return false;
    }
    uint8_t header[8]{};
    in.read(reinterpret_cast<char*>(header), 8);
    if (in.gcount() != 8 || std::memcmp(header, "GGUF", 4) != 0) {
        error_out = "invalid gguf file: missing GGUF magic";
        return false;
    }
    const uint32_t ver = static_cast<uint32_t>(header[4]) |
                         (static_cast<uint32_t>(header[5]) << 8) |
                         (static_cast<uint32_t>(header[6]) << 16) |
                         (static_cast<uint32_t>(header[7]) << 24);
    if (ver < 2 || ver > 3) {
        error_out = "invalid gguf file: unsupported GGUF version";
        return false;
    }
    return true;
}

bool validate_safetensors_header(const std::filesystem::path& path, std::string& error_out) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize < 10) {
        error_out = "invalid safetensors file: file too small";
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        error_out = "cannot open safetensors file";
        return false;
    }
    uint8_t len_raw[8]{};
    in.read(reinterpret_cast<char*>(len_raw), 8);
    if (in.gcount() != 8) {
        error_out = "invalid safetensors file: truncated length prefix";
        return false;
    }
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= static_cast<uint64_t>(len_raw[i]) << (i * 8);
    if (header_len == 0 || header_len > k_max_safetensors_header_bytes || 8 + header_len > fsize) {
        error_out = "invalid safetensors file: invalid header length";
        return false;
    }
    std::string header(static_cast<std::size_t>(header_len), '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_len));
    if (static_cast<uint64_t>(in.gcount()) != header_len) {
        error_out = "invalid safetensors file: truncated header";
        return false;
    }
    if (!parse::check_json_depth(header)) {
        error_out = "invalid safetensors file: JSON header nesting depth exceeded";
        return false;
    }
    try {
        const auto parsed = parse::json_checked<nlohmann::json>(header);
        if (!parsed.is_object()) {
            error_out = "invalid safetensors file: header is not a JSON object";
            return false;
        }
    } catch (...) {
        error_out = "invalid safetensors file: malformed JSON header";
        return false;
    }
    return true;
}

bool parse_strict_int(const Json& obj, const char* key, int lo, int hi, int& dst,
                      std::string& err) {
    const auto it = obj.find(key);
    if (it == obj.end()) return true;
    if (!it->is_number_integer() || it->is_boolean()) {
        err = std::string("'") + key + "' must be an integer";
        return false;
    }
    const int64_t v = it->get<int64_t>();
    if (v < lo || v > hi) {
        err = std::string("'") + key + "' out of range [" + std::to_string(lo) + ", " +
              std::to_string(hi) + "]";
        return false;
    }
    dst = static_cast<int>(v);
    return true;
}

Json limits_to_json(const RuntimeLimits& l) {
    return Json{
        {"max_queue", l.max_queue},
        {"max_batch", l.max_batch},
        {"max_connections", l.max_connections},
        {"rpm_limit", l.rpm_limit},
        {"tpm_limit", l.tpm_limit},
    };
}

RejectReason reject_reason_for_status(int code) noexcept {
    switch (code) {
        case 400: return RejectReason::bad_request;
        case 403: return RejectReason::forbidden;
        case 404: return RejectReason::unknown_model;
        case 409: return RejectReason::conflict;
        case 503: return RejectReason::draining;
        default: return RejectReason::internal_error;
    }
}

bool parse_admin_body_common(const HttpRequest& request, bool allow_empty, bool zdr, Json& body,
                             std::string& model, std::optional<double>& timeout_s,
                             std::string& error) {
    if (!parse_json_object(request.body, allow_empty, zdr, body, error)) return false;
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) {
            error = "'model' must be a string";
            return false;
        }
        model = m->get<std::string>();
    }
    return parse_optional_timeout_s(body, timeout_s, error);
}

int map_router_status(RouterError err) noexcept {
    switch (err) {
        case RouterError::none: return 200;
        case RouterError::unknown_model: return 404;
        case RouterError::unsupported: return 400;
        case RouterError::busy: return 409;
        case RouterError::queue_full:
        case RouterError::queue_timeout:
        case RouterError::server_draining: return 503;
        case RouterError::load_failed: return 500;
    }
    return 500;
}

}  // namespace

RateLimit::RateLimit(int rpm_limit, int tpm_limit, ClockFn clock_fn)
    : clock_fn_(std::move(clock_fn)),
      rpm_limit_(std::max(0, rpm_limit)),
      tpm_limit_(std::max(0, tpm_limit)),
      rpm_tokens_(static_cast<double>(rpm_limit_)),
      tpm_tokens_(static_cast<double>(tpm_limit_)) {}

int64_t RateLimit::now_ms_locked() const {
    return clock_fn_ ? clock_fn_() : steady_now_ms();
}

void RateLimit::refill_locked(int64_t now_ms) noexcept {
    if (!initialized_) {
        last_ms_ = now_ms;
        initialized_ = true;
        return;
    }
    if (now_ms <= last_ms_) return;
    const uint64_t diff_ms =
        static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(last_ms_);
    const double dt_ms = static_cast<double>(diff_ms);
    last_ms_ = now_ms;
    if (rpm_limit_ > 0) {
        const double cap = static_cast<double>(rpm_limit_);
        rpm_tokens_ = std::min(cap, rpm_tokens_ + dt_ms * (cap / 60000.0));
    }
    if (tpm_limit_ > 0) {
        const double cap = static_cast<double>(tpm_limit_);
        tpm_tokens_ = std::min(cap, tpm_tokens_ + dt_ms * (cap / 60000.0));
    }
}

void RateLimit::set_limits(int rpm_limit, int tpm_limit) noexcept {
    std::lock_guard lk(rate_mu_);
    rpm_limit_ = std::max(0, rpm_limit);
    tpm_limit_ = std::max(0, tpm_limit);
    rpm_tokens_ = static_cast<double>(rpm_limit_);
    tpm_tokens_ = static_cast<double>(tpm_limit_);
    initialized_ = false;
}

void RateLimit::set_clock(ClockFn clock_fn) {
    std::lock_guard lk(rate_mu_);
    clock_fn_ = std::move(clock_fn);
    initialized_ = false;
}

RateLimit::Check RateLimit::try_admit_rpm() {
    std::lock_guard lk(rate_mu_);
    if (rpm_limit_ == 0) return {LimitStatus::ok, true, 0};
    refill_locked(now_ms_locked());
    if (rpm_tokens_ < 1.0) {
        return {LimitStatus::rate_limited, false,
                retry_after_seconds(1.0 - rpm_tokens_, rpm_limit_)};
    }
    rpm_tokens_ = std::max(0.0, rpm_tokens_ - 1.0);
    return {LimitStatus::ok, true, 0};
}

RateLimit::Check RateLimit::try_admit_tpm(int prompt_tokens) {
    std::lock_guard lk(rate_mu_);
    if (tpm_limit_ == 0 || prompt_tokens <= 0) return {LimitStatus::ok, true, 0};
    if (prompt_tokens > tpm_limit_) {
        return {LimitStatus::exceeds_tpm_limit, false, 0};
    }
    refill_locked(now_ms_locked());
    const double need_tok = static_cast<double>(prompt_tokens);
    if (tpm_tokens_ < need_tok) {
        return {LimitStatus::rate_limited, false,
                retry_after_seconds(need_tok - tpm_tokens_, tpm_limit_)};
    }
    tpm_tokens_ = std::max(0.0, tpm_tokens_ - need_tok);
    return {LimitStatus::ok, true, 0};
}

RateLimit::Check RateLimit::try_admit(int prompt_tokens) {
    std::lock_guard lk(rate_mu_);
    if (rpm_limit_ == 0 && tpm_limit_ == 0) return {LimitStatus::ok, true, 0};
    if (tpm_limit_ > 0 && prompt_tokens > tpm_limit_) {
        return {LimitStatus::exceeds_tpm_limit, false, 0};
    }
    refill_locked(now_ms_locked());

    const double need_tok = static_cast<double>(std::max(0, prompt_tokens));
    int retry_s = 0;
    if (rpm_limit_ > 0 && rpm_tokens_ < 1.0) {
        retry_s = std::max(retry_s, retry_after_seconds(1.0 - rpm_tokens_, rpm_limit_));
    }
    if (tpm_limit_ > 0 && tpm_tokens_ < need_tok) {
        retry_s = std::max(retry_s, retry_after_seconds(need_tok - tpm_tokens_, tpm_limit_));
    }
    if (retry_s > 0) return {LimitStatus::rate_limited, false, retry_s};

    if (rpm_limit_ > 0) rpm_tokens_ = std::max(0.0, rpm_tokens_ - 1.0);
    if (tpm_limit_ > 0) tpm_tokens_ = std::max(0.0, tpm_tokens_ - need_tok);
    return {LimitStatus::ok, true, 0};
}

void RateLimit::charge_completion(int completion_tokens) noexcept {
    if (completion_tokens <= 0) return;
    std::lock_guard lk(rate_mu_);
    if (tpm_limit_ <= 0) return;
    refill_locked(now_ms_locked());
    tpm_tokens_ = std::max(0.0, tpm_tokens_ - static_cast<double>(completion_tokens));
}

int RateLimit::rpm_limit() const noexcept {
    std::lock_guard lk(rate_mu_);
    return rpm_limit_;
}

int RateLimit::tpm_limit() const noexcept {
    std::lock_guard lk(rate_mu_);
    return tpm_limit_;
}

bool resolve_lora_path(const std::filesystem::path& canonical_lora_dir,
                       std::string_view request_path, std::filesystem::path& resolved_out,
                       int& http_status_out, std::string& error_out) {
    if (canonical_lora_dir.empty()) {
        http_status_out = 403;
        error_out = "LoRA admin loading is disabled (configure --lora-dir)";
        return false;
    }
    if (request_path.empty() || request_path.find('\0') != std::string_view::npos) {
        http_status_out = 400;
        error_out = "'path' must be a non-empty relative path";
        return false;
    }
    if (request_path.front() == '/' || request_path.front() == '\\' ||
        (request_path.size() >= 2 && request_path[1] == ':')) {
        http_status_out = 403;
        error_out = "absolute or drive-prefixed LoRA paths are forbidden";
        return false;
    }
    const std::filesystem::path rel = os::path_from_utf8(request_path);
    if (rel.is_absolute() || rel.has_root_directory() || rel.has_root_name()) {
        http_status_out = 403;
        error_out = "absolute or rooted LoRA paths are forbidden";
        return false;
    }
    const std::filesystem::path candidate = canonical_lora_dir / rel;
    std::error_code ec;
    const std::filesystem::path weak = std::filesystem::weakly_canonical(candidate, ec);
    if (ec || !is_path_within(canonical_lora_dir, weak)) {
        http_status_out = 403;
        error_out = "LoRA path escapes --lora-dir jail";
        return false;
    }
    const std::filesystem::path canon = std::filesystem::canonical(candidate, ec);
    if (ec) {
        http_status_out = 404;
        error_out = "LoRA path not found";
        return false;
    }
    if (!is_path_within(canonical_lora_dir, canon)) {
        http_status_out = 403;
        error_out = "LoRA path escapes --lora-dir jail";
        return false;
    }
    if (std::filesystem::is_regular_file(canon, ec)) {
        if (has_safetensors_ext(canon)) {
            if (!validate_adapter_config_in_jail(canonical_lora_dir, canon.parent_path(),
                                                 http_status_out, error_out)) {
                return false;
            }
            if (!validate_safetensors_header(canon, error_out)) {
                http_status_out = 400;
                return false;
            }
            resolved_out = canon;
            return true;
        }
        if (has_gguf_ext(canon)) {
            if (!validate_gguf_header(canon, error_out)) {
                http_status_out = 400;
                return false;
            }
            resolved_out = canon;
            return true;
        }
        http_status_out = 400;
        error_out = "LoRA file must have .safetensors or .gguf extension";
        return false;
    }
    if (std::filesystem::is_directory(canon, ec)) {
        const std::filesystem::path adapter_file = canon / "adapter_model.safetensors";
        const std::filesystem::path adapter_canon = std::filesystem::canonical(adapter_file, ec);
        if (ec) {
            http_status_out = 400;
            error_out = "PEFT directory missing adapter_model.safetensors";
            return false;
        }
        if (!is_path_within(canonical_lora_dir, adapter_canon) ||
            !std::filesystem::is_regular_file(adapter_canon, ec)) {
            http_status_out = 403;
            error_out = "PEFT adapter_model.safetensors escapes --lora-dir jail";
            return false;
        }
        if (!validate_adapter_config_in_jail(canonical_lora_dir, canon, http_status_out,
                                             error_out)) {
            return false;
        }
        if (adapter_canon.parent_path() != canon &&
            !validate_adapter_config_in_jail(canonical_lora_dir, adapter_canon.parent_path(),
                                             http_status_out, error_out)) {
            return false;
        }
        if (!validate_safetensors_header(adapter_canon, error_out)) {
            http_status_out = 400;
            return false;
        }
        resolved_out = adapter_canon;
        return true;
    }
    http_status_out = 400;
    error_out = "LoRA path must be a .safetensors/.gguf file or PEFT directory";
    return false;
}

void RequestPin::release() noexcept {
    if (gate_) {
        gate_->release_in_flight();
        gate_ = nullptr;
    }
}

RequestPin ServerGate::try_admit(ServerPhase* observed_phase) noexcept {
    const ServerPhase cur = phase_.load(std::memory_order_acquire);
    if (cur != ServerPhase::ready) {
        if (observed_phase) *observed_phase = cur;
        return {};
    }
    in_flight_.fetch_add(1, std::memory_order_seq_cst);
    const ServerPhase post = phase_.load(std::memory_order_seq_cst);
    if (post != ServerPhase::ready) {
        if (observed_phase) *observed_phase = post;
        release_in_flight();
        return {};
    }
    if (observed_phase) *observed_phase = ServerPhase::ready;
    return RequestPin(this);
}

void ServerGate::release_in_flight() noexcept {
    const int rem = in_flight_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (rem <= 0) notify_waiters();
}

void ServerGate::set_ready(bool ready) noexcept {
    std::lock_guard lk(mu_);
    const ServerPhase cur = phase_.load(std::memory_order_acquire);
    if (cur == ServerPhase::draining || cur == ServerPhase::stopped) return;
    const ServerPhase next = ready ? ServerPhase::ready : ServerPhase::loading;
    if (cur != next) {
        phase_.store(next, std::memory_order_seq_cst);
        cv_.notify_all();
    }
}

uint64_t ServerGate::start_drain(Metrics* metrics) noexcept {
    std::lock_guard lk(mu_);
    if (phase_.load(std::memory_order_acquire) == ServerPhase::ready) {
        phase_.store(ServerPhase::draining, std::memory_order_seq_cst);
        if (metrics) metrics->set_draining(true);
        ++epoch_;
        cv_.notify_all();
    }
    return epoch_;
}

bool ServerGate::resume(Metrics* metrics) noexcept {
    std::lock_guard lk(mu_);
    if (stopping_ || phase_.load(std::memory_order_acquire) != ServerPhase::draining) {
        return false;
    }
    phase_.store(ServerPhase::ready, std::memory_order_seq_cst);
    if (metrics) metrics->set_draining(false);
    ++epoch_;
    cv_.notify_all();
    return true;
}

void ServerGate::start_stop(Metrics* metrics) noexcept {
    std::lock_guard lk(mu_);
    stopping_ = true;
    phase_.store(ServerPhase::draining, std::memory_order_seq_cst);
    if (metrics) metrics->set_draining(true);
    ++epoch_;
    cv_.notify_all();
}

void ServerGate::set_cancelling() noexcept {
    std::lock_guard lk(mu_);
    cancelling_ = true;
    ++epoch_;
    cv_.notify_all();
}

void ServerGate::set_stopped() noexcept {
    std::lock_guard lk(mu_);
    phase_.store(ServerPhase::stopped, std::memory_order_seq_cst);
    ++epoch_;
    cv_.notify_all();
}

void ServerGate::notify_waiters() noexcept {
    std::lock_guard lk(mu_);
    cv_.notify_all();
}

bool ServerGate::wait_drain(uint64_t expected_epoch, double timeout_s,
                            CancelToken cancel) noexcept {
    std::unique_lock lk(mu_);
    auto still_draining = [&] {
        return in_flight_.load(std::memory_order_seq_cst) > 0 && epoch_ == expected_epoch &&
               !cancelling_ && !cancel.is_requested() &&
               phase_.load(std::memory_order_acquire) == ServerPhase::draining;
    };
    if (!std::isfinite(timeout_s) || timeout_s <= 0.0) return still_draining();
    const auto deadline = Clock::now() + clamp_timeout_duration(timeout_s);
    cv_.wait_until(lk, deadline, [&] { return !still_draining(); });
    return still_draining();
}

void ServerGate::wait_stopped() noexcept {
    std::unique_lock lk(mu_);
    cv_.wait(lk, [&] { return phase_.load(std::memory_order_acquire) == ServerPhase::stopped; });
}

Admin::Admin(ServerGate& gate, ModelRouter& router, Chat* chat, Caches* caches,
             AsyncServer* public_server, Metrics* metrics, RateLimit* rate_limit,
             AdminConfig config)
    : gate_(gate),
      router_(router),
      chat_(chat),
      caches_(caches),
      public_server_(public_server),
      metrics_(metrics),
      rate_limit_(rate_limit),
      config_(std::move(config)),
      limits_(config_.initial_limits) {
    if (metrics_) metrics_->set_runtime_limits(limits_);
}

RuntimeLimits Admin::limits() const {
    std::lock_guard lock(limits_mu_);
    return limits_;
}

HttpResponse Admin::fail(int status, std::string_view message,
                         std::vector<std::pair<std::string, std::string>> headers,
                         RejectReason reason, const std::optional<std::string>& param) {
    if (metrics_) metrics_->record_rejection(reason);
    return make_json_response(status, error_body(status, message, param), std::move(headers));
}

HttpResponse Admin::fail_router(const RouterStatus& status, std::string_view fallback_message,
                                std::vector<std::pair<std::string, std::string>> headers,
                                int code_override, std::optional<RejectReason> reason_override) {
    const int code = code_override > 0 ? code_override : map_router_status(status.error);
    return fail(code, sanitize_admin_router_detail(status, config_.zdr, fallback_message),
                std::move(headers), reason_override.value_or(reject_reason_for_status(code)));
}

HttpResponse Admin::on_request(const HttpRequest& request,
                               std::vector<std::pair<std::string, std::string>> headers,
                               CancelToken cancel) {
    const auto error_headers = headers;
    try {
        const RouteMatch matched = match_route(request.path, true, true);
        if (!matched.route) {
            return fail(404, "no admin route for " + request.method + " " + request.path,
                        std::move(headers), RejectReason::not_found);
        }
        const RouteSpec& route = *matched.route;
        const std::size_t max_body =
            route.max_body_bytes > 0 ? route.max_body_bytes : k_admin_route_max_body_bytes;
        if (request.body.size() > max_body) {
            return fail(413, "admin request body exceeds 64 KiB limit", std::move(headers),
                        RejectReason::payload_too_large);
        }
        if (!route_allows_method(route, request.method, true)) {
            headers.emplace_back("Allow", std::string(allow_header_for(route, true, false)));
            return fail(405, "method not allowed", std::move(headers), RejectReason::bad_request);
        }
        switch (route.id) {
            case RouteId::admin_requests:
                return on_requests_list(std::move(headers));
            case RouteId::admin_limits:
                return request.method == "PATCH" ? on_patch_limits(request, std::move(headers))
                                                 : on_get_limits(std::move(headers));
            case RouteId::admin_drain:
                return on_drain(request, std::move(headers), cancel);
            case RouteId::admin_resume:
                return on_resume(std::move(headers));
            case RouteId::admin_cache_flush:
                return on_cache_flush(request, std::move(headers), cancel);
            case RouteId::admin_cache_park:
                return on_cache_park(request, std::move(headers), cancel);
            case RouteId::admin_models_load:
            case RouteId::admin_models_unload:
            case RouteId::admin_models_sleep:
            case RouteId::admin_models_wake:
                return on_model_op(route.id, request, std::move(headers), cancel);
            case RouteId::admin_lora_load:
                return on_lora_load(request, std::move(headers), cancel);
            case RouteId::admin_lora_unload:
                return on_lora_unload(request, std::move(headers), cancel);
            case RouteId::admin_request_cancel:
                return on_request_cancel(matched.param, std::move(headers));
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
            case RouteId::chat_completions:
            case RouteId::completions:
            case RouteId::responses:
            case RouteId::messages:
            case RouteId::messages_count_tokens:
            case RouteId::stats:
            case RouteId::stats_history:
            case RouteId::logs:
            case RouteId::metrics:
            case RouteId::admin_events:
                return fail(404, "no admin route for " + request.method + " " + request.path,
                            std::move(headers), RejectReason::not_found);
        }
        return fail(404, "no admin route for " + request.method + " " + request.path,
                    std::move(headers), RejectReason::not_found);
    } catch (const std::exception& e) {
        return fail(500, config_.zdr ? std::string("internal error") : std::string(e.what()),
                    error_headers, RejectReason::internal_error);
    } catch (...) {
        return fail(500, "internal error", error_headers, RejectReason::internal_error);
    }
}

HttpResponse Admin::on_drain(const HttpRequest& request,
                             std::vector<std::pair<std::string, std::string>> headers,
                             CancelToken cancel) {
    Json body;
    std::string unused_model;
    std::optional<double> opt_timeout;
    std::string error;
    if (!parse_admin_body_common(request, true, config_.zdr, body, unused_model, opt_timeout,
                                 error)) {
        return fail(400, error, std::move(headers));
    }
    bool wait = false;
    if (const Json* w = find_non_null(body, "wait")) {
        if (!w->is_boolean()) return fail(400, "'wait' must be a boolean", std::move(headers));
        wait = w->get<bool>();
    }
    const double timeout_s = opt_timeout.value_or(30.0);
    const uint64_t epoch = gate_.start_drain(metrics_);
    const bool timed_out = wait ? gate_.wait_drain(epoch, timeout_s, cancel) : false;
    const ServerPhase current = gate_.phase();
    const int inflight = gate_.in_flight();
    return make_json_response(
        200,
        Json{{"status", "ok"},
             {"phase", std::string(name_of(current))},
             {"in_flight", inflight},
             {"timed_out", timed_out}},
        std::move(headers));
}

HttpResponse Admin::on_resume(std::vector<std::pair<std::string, std::string>> headers) {
    if (!gate_.resume(metrics_)) {
        return fail(409, "cannot resume server in current phase", std::move(headers),
                    RejectReason::conflict);
    }
    const ServerPhase current = gate_.phase();
    return make_json_response(200, Json{{"status", "ok"}, {"phase", std::string(name_of(current))}},
                              std::move(headers));
}

HttpResponse Admin::on_cache_flush(const HttpRequest& request,
                                   std::vector<std::pair<std::string, std::string>> headers,
                                   CancelToken cancel) {
    Json body;
    std::string model;
    std::optional<double> timeout_s;
    std::string error;
    if (!parse_admin_body_common(request, true, config_.zdr, body, model, timeout_s, error)) {
        return fail(400, error, std::move(headers));
    }
    std::string tier_str = "all";
    if (const Json* t = find_non_null(body, "tier")) {
        if (!t->is_string()) return fail(400, "'tier' must be a string", std::move(headers));
        tier_str = parse::ascii_lower(parse::trim_ascii(t->get<std::string>()));
    }
    const auto mask = tier::parse_tier_mask(tier_str);
    if (!mask.has_value()) {
        return fail(400, "invalid tier (expected all, l1, l2, or l3)", std::move(headers),
                    RejectReason::bad_request, "tier");
    }
    const RouterStatus status = caches_ ? caches_->clear_all(model, *mask, cancel, timeout_s)
                                        : router_.clear_caches(model, *mask, cancel, timeout_s);
    if (!status.ok()) return fail_router(status, "cache flush failed", std::move(headers));
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", model.empty() ? "all" : model}, {"tier", tier_str}},
        std::move(headers));
}

HttpResponse Admin::on_cache_park(const HttpRequest& request,
                                  std::vector<std::pair<std::string, std::string>> headers,
                                  CancelToken cancel) {
    Json body;
    std::string model;
    std::optional<double> timeout_s;
    std::string error;
    if (!parse_admin_body_common(request, true, config_.zdr, body, model, timeout_s, error)) {
        return fail(400, error, std::move(headers));
    }
    std::size_t parked = 0;
    const RouterStatus status = router_.force_park_caches(model, &parked, cancel, timeout_s);
    if (!status.ok()) return fail_router(status, "cache park failed", std::move(headers));
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", model.empty() ? "all" : model}, {"parked", parked}},
        std::move(headers));
}

HttpResponse Admin::on_model_op(RouteId route_id, const HttpRequest& request,
                                std::vector<std::pair<std::string, std::string>> headers,
                                CancelToken cancel) {
    Json body;
    std::string target;
    std::optional<double> timeout_s;
    std::string error;
    if (!parse_admin_body_common(request, true, config_.zdr, body, target, timeout_s, error)) {
        return fail(400, error, std::move(headers));
    }
    if (target.empty()) target = router_.default_model_id();

    RouterStatus status{RouterError::unsupported, "unsupported model operation"};
    if (route_id == RouteId::admin_models_load) status = router_.load(target, cancel);
    else if (route_id == RouteId::admin_models_unload) {
        status = router_.unload(target, cancel, timeout_s);
    } else if (route_id == RouteId::admin_models_sleep) {
        status = router_.sleep(target, cancel, timeout_s);
    } else if (route_id == RouteId::admin_models_wake) {
        status = router_.wake(target, cancel);
    }
    if (!status.ok()) return fail_router(status, "model operation failed", std::move(headers));
    const auto snapshot = router_.find(target);
    const std::string phase_name =
        snapshot.has_value() ? std::string(name_of(snapshot->phase)) : "unknown";
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", target}, {"state", phase_name}}, std::move(headers));
}

HttpResponse Admin::on_lora_load(const HttpRequest& request,
                                 std::vector<std::pair<std::string, std::string>> headers,
                                 CancelToken cancel) {
    if (config_.canonical_lora_dir.empty()) {
        return fail(403, "LoRA admin loading is disabled (configure --lora-dir)", std::move(headers),
                    RejectReason::forbidden);
    }
    Json body;
    std::string model;
    std::optional<double> timeout_s;
    std::string error;
    if (!parse_admin_body_common(request, false, config_.zdr, body, model, timeout_s, error)) {
        return fail(400, error, std::move(headers));
    }
    if (model.empty()) model = router_.default_model_id();
    if (!router_.has_model(model)) {
        return fail(404, "unknown model '" + model + "'", std::move(headers),
                    RejectReason::unknown_model);
    }

    const Json* id_field = find_non_null(body, "adapter_id");
    const Json* path_field = find_non_null(body, "path");
    if (!id_field || !id_field->is_string() || id_field->get<std::string>().empty()) {
        return fail(400, "'adapter_id' must be a non-empty string", std::move(headers));
    }
    if (!path_field || !path_field->is_string()) {
        return fail(400, "'path' must be a string", std::move(headers));
    }
    double strength = 1.0;
    if (const Json* strength_field = find_non_null(body, "strength")) {
        if (!strength_field->is_number() || strength_field->is_boolean()) {
            return fail(400, "'strength' must be a finite number", std::move(headers));
        }
        strength = strength_field->get<double>();
    }
    if (!std::isfinite(strength) || strength < -10.0 || strength > 10.0) {
        return fail(400, "'strength' must be finite and in [-10, 10]", std::move(headers));
    }

    const std::string request_path = path_field->get<std::string>();
    std::filesystem::path resolved;
    int path_status = 400;
    if (!resolve_lora_path(config_.canonical_lora_dir, request_path, resolved, path_status,
                           error)) {
        const RejectReason reject_reason = path_status == 404 ? RejectReason::not_found
                                                              : reject_reason_for_status(path_status);
        return fail(path_status, error, std::move(headers), reject_reason);
    }

    const std::string adapter_id = id_field->get<std::string>();
    bool duplicate = false;
    int revalidate_status = 0;
    const RouterStatus status = router_.mutate_loras(
        model,
        [&](std::vector<LoraAdapterSpec>& loras) -> RouterStatus {
            for (const LoraAdapterSpec& existing : loras) {
                if (existing.id == adapter_id) {
                    duplicate = true;
                    return {RouterError::busy, "duplicate adapter_id '" + adapter_id + "'"};
                }
            }
            if (loras.size() >= k_max_stacked_adapters) {
                return {RouterError::unsupported, "maximum of 4 stacked LoRA adapters exceeded"};
            }
            std::filesystem::path rechecked;
            int recheck_status = 400;
            std::string recheck_error;
            if (!resolve_lora_path(config_.canonical_lora_dir, request_path, rechecked,
                                   recheck_status, recheck_error)) {
                revalidate_status = recheck_status;
                return {RouterError::unsupported, std::move(recheck_error)};
            }
            loras.push_back(LoraAdapterSpec{
                .id = adapter_id,
                .path = std::move(rechecked),
                .strength = static_cast<float>(strength),
                .mode = LoraMode::folded,
            });
            return {RouterError::none, {}};
        },
        cancel, timeout_s);
    if (!status.ok()) {
        return fail_router(status, "LoRA load failed", std::move(headers),
                           revalidate_status > 0 ? revalidate_status : (duplicate ? 409 : 0));
    }
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", model}, {"adapter_id", adapter_id}},
        std::move(headers));
}

HttpResponse Admin::on_lora_unload(const HttpRequest& request,
                                   std::vector<std::pair<std::string, std::string>> headers,
                                   CancelToken cancel) {
    if (config_.canonical_lora_dir.empty()) {
        return fail(403, "LoRA admin unloading is disabled (configure --lora-dir)",
                    std::move(headers), RejectReason::forbidden);
    }
    Json body;
    std::string model;
    std::optional<double> timeout_s;
    std::string error;
    if (!parse_admin_body_common(request, false, config_.zdr, body, model, timeout_s, error)) {
        return fail(400, error, std::move(headers));
    }
    if (model.empty()) model = router_.default_model_id();
    if (!router_.has_model(model)) {
        return fail(404, "unknown model '" + model + "'", std::move(headers),
                    RejectReason::unknown_model);
    }
    const Json* id_field = find_non_null(body, "adapter_id");
    if (!id_field || !id_field->is_string() || id_field->get<std::string>().empty()) {
        return fail(400, "'adapter_id' must be a non-empty string", std::move(headers));
    }
    const std::string adapter_id = id_field->get<std::string>();
    bool missing = false;
    const RouterStatus status = router_.mutate_loras(
        model,
        [&](std::vector<LoraAdapterSpec>& loras) -> RouterStatus {
            const std::size_t before = loras.size();
            loras.erase(std::remove_if(loras.begin(), loras.end(),
                                       [&](const LoraAdapterSpec& l) { return l.id == adapter_id; }),
                        loras.end());
            if (loras.size() == before) {
                missing = true;
                return {RouterError::unknown_model, "unknown adapter_id '" + adapter_id + "'"};
            }
            return {RouterError::none, {}};
        },
        cancel, timeout_s);
    if (!status.ok()) {
        return fail_router(status, "LoRA unload failed", std::move(headers), missing ? 404 : 0,
                           missing ? std::optional<RejectReason>(RejectReason::not_found)
                                   : std::nullopt);
    }
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", model}, {"adapter_id", adapter_id}},
        std::move(headers));
}

HttpResponse Admin::on_requests_list(std::vector<std::pair<std::string, std::string>> headers) {
    Json requests = Json::array();
    auto append_snapshot = [&](const engine::JobSnapshot& s) {
        const std::string protocol = chat_ ? chat_->protocol_for_job(s.job_id) : std::string();
        requests.push_back(Json{
            {"job_id", s.job_id},
            {"request_id", s.request_id},
            {"trace_id", s.trace_id},
            {"model", s.model_id},
            {"protocol", protocol},
            {"phase", s.phase},
            {"prompt_tokens", s.prompt_tokens},
            {"reused_tokens", s.reused_tokens},
            {"prefill_done", s.prefill_done},
            {"prefill_total", s.prefill_total},
            {"generated_tokens", s.generated_tokens},
            {"elapsed_s", s.elapsed_s},
            {"queue_wait_s", s.queue_wait_s},
            {"tok_s", s.tok_s},
            {"cancel_requested", s.cancel_requested},
        });
    };
    for (const engine::JobSnapshot& s : router_.in_flight_requests()) append_snapshot(s);
    if (chat_) {
        for (const engine::JobSnapshot& s : chat_->pending_requests()) append_snapshot(s);
    }
    return make_json_response(200, Json{{"requests", std::move(requests)}}, std::move(headers));
}

HttpResponse Admin::on_request_cancel(std::string_view id,
                                      std::vector<std::pair<std::string, std::string>> headers) {
    bool cancelled = router_.cancel_request(id, CancelReason::admin_cancel);
    if (!cancelled && chat_) {
        cancelled = chat_->cancel_pending(id, CancelReason::admin_cancel);
    }
    if (!cancelled) {
        return fail(404, "request not found: " + std::string(id), std::move(headers),
                    RejectReason::not_found);
    }
    return make_json_response(200, Json{{"status", "cancelled"}, {"id", std::string(id)}},
                              std::move(headers));
}

HttpResponse Admin::on_get_limits(std::vector<std::pair<std::string, std::string>> headers) {
    std::lock_guard lock(limits_mu_);
    return make_json_response(200, limits_to_json(limits_), std::move(headers));
}

HttpResponse Admin::on_patch_limits(const HttpRequest& request,
                                    std::vector<std::pair<std::string, std::string>> headers) {
    Json body;
    std::string error;
    if (!parse_json_object(request.body, false, config_.zdr, body, error)) {
        return fail(400, error, std::move(headers));
    }
    static const std::unordered_set<std::string> k_allowed = {
        "max_queue", "max_batch", "max_connections", "rpm_limit", "tpm_limit",
    };
    for (const auto& [k, _] : body.items()) {
        if (!k_allowed.contains(k)) {
            return fail(400, "unknown limit field: " + k, std::move(headers),
                        RejectReason::bad_request, k);
        }
    }

    std::lock_guard lock(limits_mu_);
    RuntimeLimits candidate = limits_;
    const int max_supported_batch = router_.active_max_batch();
    if (!parse_strict_int(body, "max_queue", 0, 4096, candidate.max_queue, error) ||
        !parse_strict_int(body, "max_connections", 1, 65536, candidate.max_connections, error) ||
        !parse_strict_int(body, "rpm_limit", 0, 10000000, candidate.rpm_limit, error) ||
        !parse_strict_int(body, "tpm_limit", 0, 1000000000, candidate.tpm_limit, error)) {
        return fail(400, error, std::move(headers));
    }
    if (body.contains("max_batch")) {
        if (!parse_strict_int(body, "max_batch", 1, max_supported_batch, candidate.max_batch,
                              error)) {
            return fail(400, error, std::move(headers), RejectReason::bad_request, "max_batch");
        }
        if (!router_.set_max_batch_limit(candidate.max_batch)) {
            return fail(400, "engine rejected requested max_batch", std::move(headers),
                        RejectReason::bad_request, "max_batch");
        }
    }
    if (candidate.max_queue != limits_.max_queue) router_.set_max_queue(candidate.max_queue);
    if (candidate.max_connections != limits_.max_connections && public_server_) {
        public_server_->set_max_connections(candidate.max_connections);
    }
    if ((candidate.rpm_limit != limits_.rpm_limit || candidate.tpm_limit != limits_.tpm_limit) &&
        rate_limit_) {
        rate_limit_->set_limits(candidate.rpm_limit, candidate.tpm_limit);
    }
    limits_ = candidate;
    if (metrics_) metrics_->set_runtime_limits(limits_);
    return make_json_response(200, limits_to_json(limits_), std::move(headers));
}

}  // namespace seppia::serve

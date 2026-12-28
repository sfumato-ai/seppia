#pragma once

#include "serve/metrics.h"
#include "serve/openai.h"
#include "serve/reactor.h"
#include "serve/router.h"
#include "serve/routes.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {

class ChatDispatcher;
struct DrainState;

inline constexpr std::size_t k_admin_max_body_bytes = k_admin_route_max_body_bytes;

enum class ServerPhase : uint8_t {
    loading,
    ready,
    draining,
    stopped,
};

constexpr std::string_view name_of(ServerPhase phase) noexcept {
    switch (phase) {
        case ServerPhase::loading: return "loading";
        case ServerPhase::ready: return "ready";
        case ServerPhase::draining: return "draining";
        case ServerPhase::stopped: return "stopped";
    }
    return "unknown";
}

struct RuntimeLimits {
    int max_queue = 64;
    int max_batch = 1;
    int max_connections = 1024;
    int rpm_limit = 0;
    int tpm_limit = 0;
};

enum class AdmitStatus : uint8_t {
    ok = 0,
    rate_limited,
    exceeds_tpm_limit,
};

struct AdmitResult {
    AdmitStatus status = AdmitStatus::ok;
    bool allowed = true;
    int retry_after_s = 0;
};

class RateLimiter {
  public:
    using ClockFn = std::function<int64_t()>;

    explicit RateLimiter(int rpm_limit = 0, int tpm_limit = 0, ClockFn clock_fn = {});

    void set_limits(int rpm_limit, int tpm_limit) noexcept;
    void set_clock(ClockFn clock_fn);

    AdmitResult try_admit_rpm();
    AdmitResult try_admit_tpm(int prompt_tokens);
    AdmitResult try_admit(int prompt_tokens);
    void charge_completion(int completion_tokens) noexcept;

    int rpm_limit() const noexcept;
    int tpm_limit() const noexcept;

  private:
    int64_t now_ms_locked() const;
    void refill_locked(int64_t now_ms) noexcept;

    mutable std::mutex rate_mu_;
    ClockFn clock_fn_;
    int rpm_limit_ = 0;
    int tpm_limit_ = 0;
    double rpm_tokens_ = 0.0;
    double tpm_tokens_ = 0.0;
    int64_t last_ms_ = 0;
    bool initialized_ = false;
};

bool resolve_lora_path(const std::filesystem::path& canonical_lora_dir, std::string_view req_path,
                       std::filesystem::path& resolved_out, int& http_status_out,
                       std::string& err_out);

class DrainPin {
  public:
    DrainPin() noexcept = default;
    explicit DrainPin(DrainState* state) noexcept : state_(state) {}
    ~DrainPin() noexcept { release(); }

    DrainPin(const DrainPin&) = delete;
    DrainPin& operator=(const DrainPin&) = delete;
    DrainPin(DrainPin&& other) noexcept : state_(std::exchange(other.state_, nullptr)) {}
    DrainPin& operator=(DrainPin&& other) noexcept {
        if (this != &other) {
            release();
            state_ = std::exchange(other.state_, nullptr);
        }
        return *this;
    }

    explicit operator bool() const noexcept { return state_ != nullptr; }
    void release() noexcept;

  private:
    DrainState* state_ = nullptr;
};

struct DrainState {
    std::atomic<ServerPhase> phase{ServerPhase::ready};
    std::atomic<int> in_flight{0};
    mutable std::mutex mu;
    std::condition_variable cv;
    uint64_t epoch = 0;
    bool shutting_down = false;
    bool shutdown_cancelling = false;

    explicit DrainState(ServerPhase initial = ServerPhase::ready) noexcept : phase(initial) {}
    DrainState(const DrainState&) = delete;
    DrainState& operator=(const DrainState&) = delete;

    ServerPhase current_phase() const noexcept { return phase.load(std::memory_order_acquire); }
    int in_flight_count() const noexcept { return in_flight.load(std::memory_order_acquire); }

    DrainPin try_admit(ServerPhase* observed_phase = nullptr) noexcept;
    void release_in_flight() noexcept;
    void set_ready(bool ready) noexcept;
    uint64_t enter_drain(Metrics* metrics = nullptr) noexcept;
    bool resume(Metrics* metrics = nullptr) noexcept;
    void begin_shutdown(Metrics* metrics = nullptr) noexcept;
    void mark_shutdown_cancelling() noexcept;
    void mark_stopped() noexcept;
    void notify_waiters() noexcept;
    bool wait_drain(uint64_t expected_epoch, double timeout_s, CancelToken cancel = {}) noexcept;
    void wait_stopped() noexcept;
};

struct AdminConfig {
    std::filesystem::path canonical_lora_dir;
    RuntimeLimits initial_limits{};
    bool zdr = false;
};

class Admin {
  public:
    Admin(DrainState& drain, ModelRouter& router, ChatDispatcher* chat = nullptr,
          Caches* caches = nullptr, AsyncServer* public_server = nullptr,
          Metrics* metrics = nullptr, RateLimiter* rate_limiter = nullptr,
          AdminConfig config = {});

    Admin(const Admin&) = delete;
    Admin& operator=(const Admin&) = delete;

    HttpResponse handle(const HttpRequest& req,
                        std::vector<std::pair<std::string, std::string>> hdrs,
                        CancelToken cancel = {});

    RuntimeLimits limits() const;

  private:
    HttpResponse handle_drain(const HttpRequest& req,
                              std::vector<std::pair<std::string, std::string>> hdrs,
                              CancelToken cancel);
    HttpResponse handle_resume(std::vector<std::pair<std::string, std::string>> hdrs);
    HttpResponse handle_cache_flush(const HttpRequest& req,
                                    std::vector<std::pair<std::string, std::string>> hdrs,
                                    CancelToken cancel);
    HttpResponse handle_cache_park(const HttpRequest& req,
                                   std::vector<std::pair<std::string, std::string>> hdrs,
                                   CancelToken cancel);
    HttpResponse handle_model_op(RouteId route_id, const HttpRequest& req,
                                 std::vector<std::pair<std::string, std::string>> hdrs,
                                 CancelToken cancel);
    HttpResponse handle_lora_load(const HttpRequest& req,
                                  std::vector<std::pair<std::string, std::string>> hdrs,
                                  CancelToken cancel);
    HttpResponse handle_lora_unload(const HttpRequest& req,
                                    std::vector<std::pair<std::string, std::string>> hdrs,
                                    CancelToken cancel);
    HttpResponse handle_requests_list(std::vector<std::pair<std::string, std::string>> hdrs);
    HttpResponse handle_request_cancel(std::string_view id,
                                       std::vector<std::pair<std::string, std::string>> hdrs);
    HttpResponse handle_get_limits(std::vector<std::pair<std::string, std::string>> hdrs);
    HttpResponse handle_patch_limits(const HttpRequest& req,
                                     std::vector<std::pair<std::string, std::string>> hdrs);

    HttpResponse fail(int status, std::string_view msg,
                      std::vector<std::pair<std::string, std::string>> hdrs,
                      RejectReason reason = RejectReason::bad_request,
                      const std::optional<std::string>& param = std::nullopt);
    HttpResponse fail_router(const RouterResult& r, std::string_view fallback_msg,
                             std::vector<std::pair<std::string, std::string>> hdrs,
                             int code_override = 0,
                             std::optional<RejectReason> reason_override = std::nullopt);

    DrainState& drain_;
    ModelRouter& router_;
    ChatDispatcher* chat_ = nullptr;
    Caches* caches_ = nullptr;
    AsyncServer* public_server_ = nullptr;
    Metrics* metrics_ = nullptr;
    RateLimiter* rate_limiter_ = nullptr;
    AdminConfig config_;
    mutable std::mutex limits_mu_;
    RuntimeLimits limits_{};
};

}  // namespace seppia::serve

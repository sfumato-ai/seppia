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
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {

class Caches;
class Chat;
class ServerGate;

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

enum class LimitStatus : uint8_t {
    ok = 0,
    rate_limited,
    exceeds_tpm_limit,
};

class RateLimit {
  public:
    struct Check {
        LimitStatus status = LimitStatus::ok;
        bool allowed = true;
        int retry_after_s = 0;
    };

    explicit RateLimit(int rpm_limit = 0, int tpm_limit = 0) noexcept;

    void set_limits(int rpm_limit, int tpm_limit) noexcept;

    Check try_admit_rpm(std::optional<int64_t> now_ms = std::nullopt) noexcept;
    Check try_admit_tpm(int prompt_tokens, std::optional<int64_t> now_ms = std::nullopt) noexcept;
    Check try_admit(int prompt_tokens, std::optional<int64_t> now_ms = std::nullopt) noexcept;
    void charge_completion(int completion_tokens,
                           std::optional<int64_t> now_ms = std::nullopt) noexcept;

    int rpm_limit() const noexcept;
    int tpm_limit() const noexcept;

  private:
    void refill_locked(int64_t now_ms) noexcept;

    mutable std::mutex rate_mu_;
    int rpm_limit_ = 0;
    int tpm_limit_ = 0;
    double rpm_tokens_ = 0.0;
    double tpm_tokens_ = 0.0;
    int64_t last_ms_ = 0;
    bool initialized_ = false;
};

bool resolve_lora_path(const std::filesystem::path& canonical_lora_dir,
                       std::string_view request_path, std::filesystem::path& resolved_out,
                       int& http_status_out, std::string& error_out);

class RequestPin {
  public:
    RequestPin() noexcept = default;
    explicit RequestPin(ServerGate* gate) noexcept : gate_(gate) {}
    ~RequestPin() noexcept { release(); }

    RequestPin(const RequestPin&) = delete;
    RequestPin& operator=(const RequestPin&) = delete;
    RequestPin(RequestPin&& other) noexcept : gate_(std::exchange(other.gate_, nullptr)) {}
    RequestPin& operator=(RequestPin&& other) noexcept {
        if (this != &other) {
            release();
            gate_ = std::exchange(other.gate_, nullptr);
        }
        return *this;
    }

    explicit operator bool() const noexcept { return gate_ != nullptr; }
    void release() noexcept;

  private:
    ServerGate* gate_ = nullptr;
};

class ServerGate {
  public:
    explicit ServerGate(ServerPhase initial = ServerPhase::ready) noexcept : phase_(initial) {}
    ServerGate(const ServerGate&) = delete;
    ServerGate& operator=(const ServerGate&) = delete;

    ServerPhase phase() const noexcept { return phase_.load(std::memory_order_acquire); }
    int in_flight() const noexcept { return in_flight_.load(std::memory_order_acquire); }

    RequestPin try_admit(ServerPhase* observed_phase = nullptr) noexcept;
    void release_in_flight() noexcept;
    void set_ready(bool ready) noexcept;
    uint64_t start_drain(Metrics* metrics = nullptr) noexcept;
    bool resume(Metrics* metrics = nullptr) noexcept;
    void start_stop(Metrics* metrics = nullptr) noexcept;
    void set_cancelling() noexcept;
    void set_stopped() noexcept;
    void notify_waiters() noexcept;
    bool wait_drain(uint64_t expected_epoch, double timeout_s, CancelToken cancel = {}) noexcept;
    void wait_stopped() noexcept;

  private:
    std::atomic<ServerPhase> phase_{ServerPhase::ready};
    std::atomic<int> in_flight_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    uint64_t epoch_ = 0;
    bool stopping_ = false;
    bool cancelling_ = false;
};

struct AdminConfig {
    std::filesystem::path canonical_lora_dir;
    RuntimeLimits initial_limits{};
    bool zdr = false;
};

class Admin {
  public:
    Admin(ServerGate& gate, ModelRouter& router, Chat* chat = nullptr, Caches* caches = nullptr,
          AsyncServer* public_server = nullptr, Metrics* metrics = nullptr,
          RateLimit* rate_limit = nullptr, AdminConfig config = {});

    Admin(const Admin&) = delete;
    Admin& operator=(const Admin&) = delete;

    HttpResponse on_request(const HttpRequest& request,
                            std::vector<std::pair<std::string, std::string>> headers,
                            CancelToken cancel = {});

    RuntimeLimits limits() const;

  private:
    HttpResponse on_drain(const HttpRequest& request,
                          std::vector<std::pair<std::string, std::string>> headers,
                          CancelToken cancel);
    HttpResponse on_resume(std::vector<std::pair<std::string, std::string>> headers);
    HttpResponse on_cache_flush(const HttpRequest& request,
                                std::vector<std::pair<std::string, std::string>> headers,
                                CancelToken cancel);
    HttpResponse on_cache_park(const HttpRequest& request,
                               std::vector<std::pair<std::string, std::string>> headers,
                               CancelToken cancel);
    HttpResponse on_model_op(RouteId route_id, const HttpRequest& request,
                             std::vector<std::pair<std::string, std::string>> headers,
                             CancelToken cancel);
    HttpResponse on_lora_load(const HttpRequest& request,
                              std::vector<std::pair<std::string, std::string>> headers,
                              CancelToken cancel);
    HttpResponse on_lora_unload(const HttpRequest& request,
                                std::vector<std::pair<std::string, std::string>> headers,
                                CancelToken cancel);
    HttpResponse on_requests_list(std::vector<std::pair<std::string, std::string>> headers);
    HttpResponse on_request_cancel(std::string_view id,
                                   std::vector<std::pair<std::string, std::string>> headers);
    HttpResponse on_get_limits(std::vector<std::pair<std::string, std::string>> headers);
    HttpResponse on_patch_limits(const HttpRequest& request,
                                 std::vector<std::pair<std::string, std::string>> headers);

    HttpResponse fail(int status, std::string_view message,
                      std::vector<std::pair<std::string, std::string>> headers,
                      RejectReason reason = RejectReason::bad_request,
                      const std::optional<std::string>& param = std::nullopt);
    HttpResponse fail_router(const RouterStatus& status, std::string_view fallback_message,
                             std::vector<std::pair<std::string, std::string>> headers,
                             int code_override = 0,
                             std::optional<RejectReason> reason_override = std::nullopt);

    ServerGate& gate_;
    ModelRouter& router_;
    Chat* chat_ = nullptr;
    Caches* caches_ = nullptr;
    AsyncServer* public_server_ = nullptr;
    Metrics* metrics_ = nullptr;
    RateLimit* rate_limit_ = nullptr;
    AdminConfig config_;
    mutable std::mutex limits_mu_;
    RuntimeLimits limits_{};
};

}  // namespace seppia::serve

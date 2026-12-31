#pragma once

#include "core/string_map.h"
#include "engine/scheduler.h"
#include "seppia/engine.h"
#include "serve/admin.h"
#include "serve/history.h"
#include "serve/media.h"
#include "serve/metrics.h"
#include "serve/openai.h"
#include "serve/pipeline.h"
#include "serve/protocol.h"
#include "serve/reactor.h"
#include "serve/router.h"
#include "serve/trace.h"
#include "text/chat.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::serve {

struct ServerOptions {
    int max_queue = 4;
    int max_model_len = 0;
    std::string model_id;
    Sampling sampling{};
    ImageOptions images{};
    bool structured_outputs = true;
    std::string default_effort;
    int thinking_max_tokens = 0;
    int thinking_answer_reserve_tokens = 0;
    int thinking_loop_ngram_tokens = 0;
    std::string thinking_close_note{text::k_default_thinking_close_note};
    std::string thinking_loop_note{text::k_default_thinking_loop_note};
    std::string api_key;
    std::string admin_api_key;
    tier::CacheIsolation cache_isolation = tier::CacheIsolation::global;
    std::string cors_origin = "*";
    bool zdr = false;
    bool initially_ready = true;
    bool lazy_models = false;
    std::string admin_host = "127.0.0.1";
    int admin_port = 0;
    bool separate_admin_listener = false;
    std::size_t stats_history_capacity = StatsHistory::k_default_capacity;
    int stats_history_interval_ms = 1000;
    std::filesystem::path lora_dir;
    std::string default_lang = "en";
    int rpm_limit = 0;
    int tpm_limit = 0;
    AsyncServerOptions http{};
};

struct MultiModelVisionInput {
    bool initial_has_vision = false;
    bool explicit_vision_off = false;
    bool use_preset = false;
};

ImageOptions effective_image_options(const ImageOptions& base, const Engine& engine);
bool is_multi_model_vision_enabled(std::span<const ModelSpec> specs,
                                   MultiModelVisionInput input) noexcept;

class Chat {
  public:
    Chat(ModelRouter& router, Metrics& metrics, ServerOptions options = {},
         StatsHistory* stats_history = nullptr, RateLimit* rate_limit = nullptr);
    ~Chat();

    Chat(const Chat&) = delete;
    Chat& operator=(const Chat&) = delete;

    const std::string& model_id() const noexcept { return default_model_id_; }
    int max_model_len() const noexcept;
    bool is_zdr() const noexcept { return caches_.is_zdr(); }
    const Zdr& zdr() const noexcept { return caches_.zdr(); }
    Caches& caches() noexcept { return caches_; }
    const Caches& caches() const noexcept { return caches_; }

    Json model_card(const ModelSnapshot& snap) const;
    Json lora_card(const ModelSnapshot& base, std::string_view lora) const;
    Json models_list_json() const;
    std::optional<Json> model_card_by_id(std::string_view id) const;
    Json health_json(bool is_ready, bool is_draining) const;
    Json live_stats_json() const;

    std::string protocol_for_job(std::string_view job_id) const;
    std::vector<engine::JobSnapshot> pending_requests() const;
    bool cancel_pending(std::string_view id, CancelReason reason = CancelReason::admin_cancel);
    void cancel_all_pending(CancelReason reason = CancelReason::shutdown) noexcept;

    void submit(HttpRequest request, AsyncResponseHandle handle, ApiProtocol protocol,
                std::string request_id, Trace trace,
                std::vector<std::pair<std::string, std::string>> base_headers,
                std::string_view presented_api_key, RequestPin pin = {});
    void submit_count_tokens(HttpRequest request, AsyncResponseHandle handle,
                             std::vector<std::pair<std::string, std::string>> base_headers,
                             std::string_view presented_api_key = {}, RequestPin pin = {});

    void wait_drained(double timeout_s, const std::atomic<bool>* abort_wait = nullptr) noexcept;
    void wake_drain_waiters() noexcept;
    int active_requests() const noexcept { return active_requests_.load(std::memory_order_acquire); }
    void stop_pools() noexcept;
    void close() noexcept;

  private:
    struct ActivePin;
    struct JobKeepalive;
    struct PendingCall;
    struct PendingSwapEntry;
    struct JobSession;

    void reject(const AsyncResponseHandle& handle, ApiProtocol protocol, int status,
                RejectReason reason, std::string_view message,
                std::vector<std::pair<std::string, std::string>> headers,
                const std::optional<std::string>& param = std::nullopt,
                std::string_view retry_after = {});
    void send_cancelled_if_open(const AsyncResponseHandle& handle, ApiProtocol protocol,
                                CancelReason reason,
                                std::vector<std::pair<std::string, std::string>> headers);
    void send_caught_request_error(ApiProtocol protocol, const AsyncResponseHandle& handle,
                                   std::vector<std::pair<std::string, std::string>> base_headers,
                                   std::optional<std::string> grammar_param = std::nullopt);
    void dispatch(HttpRequest request, AsyncResponseHandle handle, ApiProtocol protocol,
                  std::string request_id, Trace trace,
                  std::vector<std::pair<std::string, std::string>> base_headers,
                  std::string_view presented_api_key, bool count_tokens_only, RequestPin pin);
    void enqueue_work(TaskPool& pool, std::string_view busy_message, bool prefetch_media,
                      PendingCall call);

    bool try_cancel_queued_swap(const std::shared_ptr<PendingSwapEntry>& entry,
                                CancelReason reason) noexcept;
    void register_job_protocol(const std::string& job_id, ApiProtocol protocol);
    void unregister_job_protocol(const std::string& job_id);
    void register_pending_swap(const std::shared_ptr<PendingSwapEntry>& entry);
    void unregister_pending_swap(const std::shared_ptr<PendingSwapEntry>& entry) noexcept;
    void record_completed(const engine::Job& job, std::string_view model_id, ApiProtocol protocol,
                          const GenerateStats& stats, int output_tokens,
                          const std::optional<Clock::time_point>& first_token_at,
                          const std::optional<std::string>& finish_str);

    bool parse_protocol_request(const ModelPin& pin, PendingCall& call, CancelToken cancel,
                                uint64_t tenant_ns, ChatRequest& out);
    void run_request(PendingCall call, ModelPin pre_acquired_pin = {},
                     std::shared_ptr<std::atomic<uint8_t>> existing_cancel = {});
    void start_session(ModelPin pin, ChatRequest request, ApiProtocol protocol,
                       AsyncResponseHandle handle, std::string request_id, Trace trace,
                       std::string prefix_hash, tier::TenantKey tenant,
                       std::vector<std::pair<std::string, std::string>> base_headers,
                       std::shared_ptr<ActivePin> active_pin);

    ModelRouter& router_;
    Metrics& metrics_;
    StatsHistory* stats_history_ = nullptr;
    RateLimit* rate_limit_ = nullptr;
    const std::string default_model_id_;
    const int max_model_len_override_;
    const Sampling sampling_defaults_;
    const ImageOptions image_options_;
    const bool structured_outputs_;
    const std::string default_effort_;
    const int thinking_max_tokens_;
    const int thinking_answer_reserve_tokens_;
    const int thinking_loop_ngram_tokens_;
    const std::string thinking_close_note_;
    const std::string thinking_loop_note_;
    const tier::CacheIsolation cache_isolation_;

    std::atomic<int> active_requests_{0};
    mutable std::mutex drain_mu_;
    std::condition_variable drain_cv_;
    mutable std::mutex job_proto_mu_;
    StringMap<std::string> job_protocols_;
    mutable std::mutex pending_mu_;
    std::vector<std::shared_ptr<PendingSwapEntry>> pending_swaps_;
    Caches caches_;
    std::unique_ptr<TaskPool> swap_pool_;
    std::unique_ptr<TaskPool> sync_drain_pool_;
    std::unique_ptr<TaskPool> media_pool_;
};

}  // namespace seppia::serve

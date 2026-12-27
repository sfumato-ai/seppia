#pragma once

#include "core/os.h"
#include "engine/scheduler.h"
#include "seppia/engine.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace seppia::serve {

constexpr double k_max_router_timeout_s = 86400.0;

inline Clock::duration clamp_timeout_duration(double seconds) noexcept {
    if (!std::isfinite(seconds) || seconds <= 0.0) return Clock::duration::zero();
    const double clamped = std::min(seconds, k_max_router_timeout_s);
    const auto us = static_cast<int64_t>(clamped * 1000000.0);
    return std::chrono::duration_cast<Clock::duration>(std::chrono::microseconds(us));
}

enum class ModelState : uint8_t {
    unloaded,
    loading,
    ready,
    draining,
    parked,
};

constexpr std::string_view name_of(ModelState state) noexcept {
    switch (state) {
        case ModelState::unloaded: return "unloaded";
        case ModelState::loading: return "loading";
        case ModelState::ready: return "ready";
        case ModelState::draining: return "draining";
        case ModelState::parked: return "parked";
    }
    return "unknown";
}

enum class RouterError : uint8_t {
    none,
    unknown_model,
    queue_full,
    queue_timeout,
    server_draining,
    load_failed,
    busy,
    unsupported,
};

struct RouterResult {
    RouterError error = RouterError::none;
    std::string detail;
    bool ok() const noexcept { return error == RouterError::none; }
};

struct ModelSpec {
    std::string id;
    Options engine_options{};
    std::vector<int> device_indices{0};
    int max_model_len = 0;
    Sampling sampling_defaults{};
    std::string chat_template_override;
};

struct RouterOptions {
    int max_loaded_models = 1;
    int max_queue_per_model = 64;
    double queue_timeout_s = 60.0;
    std::size_t ram_park_budget_bytes = 0;
    std::size_t ram_floor_bytes = std::size_t{8} << 30;
    int park_monitor_interval_ms = 2000;
    std::function<std::size_t()> mem_avail_fn;
};

struct LoadedModel {
    std::unique_ptr<Engine> engine;
    text::ChatFormat fmt;
};

using ModelLoaderFn = std::function<LoadedModel(const ModelSpec&)>;

struct ModelHandle {
    ModelHandle(std::string model_id_in, std::vector<int> devices_in, int max_len_in,
                int64_t created_in, Sampling sampling_in, std::unique_ptr<Engine> engine_in,
                text::ChatFormat fmt_in, int max_queue, uint64_t model_hash_in = 0,
                uint64_t edit_hash_in = 0);
    ~ModelHandle();

    ModelHandle(const ModelHandle&) = delete;
    ModelHandle& operator=(const ModelHandle&) = delete;

    std::string model_id;
    std::vector<int> device_indices;
    int max_model_len = 0;
    int64_t created = 0;
    Sampling sampling_defaults{};
    uint64_t model_hash = 0;
    uint64_t edit_hash = 0;
    std::unique_ptr<Engine> engine;
    text::ChatFormat fmt;
    text::GrammarCache grammar;
    std::shared_ptr<Scheduler> scheduler;
};

struct ModelSlot;

class ModelPin {
  public:
    ModelPin() noexcept = default;
    ModelPin(std::shared_ptr<ModelSlot> slot, std::shared_ptr<ModelHandle> handle) noexcept;
    ~ModelPin() noexcept;

    ModelPin(const ModelPin&) = delete;
    ModelPin& operator=(const ModelPin&) = delete;
    ModelPin(ModelPin&& other) noexcept;
    ModelPin& operator=(ModelPin&& other) noexcept;

    explicit operator bool() const noexcept { return handle_ != nullptr; }
    ModelHandle* get() const noexcept { return handle_.get(); }
    ModelHandle& operator*() const noexcept { return *handle_; }
    ModelHandle* operator->() const noexcept { return handle_.get(); }
    std::optional<int32_t> lora_of(std::string_view served_name) const;

    void release() noexcept;

  private:
    std::shared_ptr<ModelSlot> slot_;
    std::shared_ptr<ModelHandle> handle_;
};

class SlotPin {
  public:
    SlotPin() noexcept = default;
    SlotPin(std::shared_ptr<ModelSlot> slot, std::shared_ptr<ModelHandle> handle,
            std::shared_ptr<Scheduler> scheduler) noexcept;
    ~SlotPin() noexcept;

    SlotPin(const SlotPin&) = delete;
    SlotPin& operator=(const SlotPin&) = delete;
    SlotPin(SlotPin&& other) noexcept;
    SlotPin& operator=(SlotPin&& other) noexcept;

    explicit operator bool() const noexcept { return handle_ != nullptr; }
    const std::shared_ptr<ModelHandle>& handle() const noexcept { return handle_; }
    const std::shared_ptr<Scheduler>& scheduler() const noexcept { return scheduler_; }

    void release() noexcept;

  private:
    friend class ModelRouter;
    static SlotPin acquire_locked(const std::shared_ptr<ModelSlot>& slot, bool ready_only,
                                  bool router_closing) noexcept;

    std::shared_ptr<ModelSlot> slot_;
    std::shared_ptr<ModelHandle> handle_;
    std::shared_ptr<Scheduler> scheduler_;
};

struct AcquireResult {
    ModelPin lease;
    RouterResult status;
};

struct ModelSnapshot {
    std::string id;
    std::vector<std::string> loras;
    ModelState state = ModelState::unloaded;
    std::vector<int> device_indices;
    int max_model_len = 0;
    int64_t created = 0;
    Sampling sampling_defaults{};
    bool has_vision = false;
    bool is_healthy = true;
    image::GridSpec vision_grid{};
    int active_leases = 0;
    std::size_t parked_bytes = 0;
    SchedulerStats queue{};
    std::optional<LiveStats> live;
};

void validate_router_options(std::vector<ModelSpec>& specs, const RouterOptions& opts,
                             bool supports_vmm_park = os::supports_vmm_ram_parking());

class ModelRouter {
  public:
    ModelRouter(std::vector<ModelSpec> specs, RouterOptions options = {},
                ModelLoaderFn factory = {});
    ~ModelRouter() noexcept;

    ModelRouter(const ModelRouter&) = delete;
    ModelRouter& operator=(const ModelRouter&) = delete;

    void adopt_loaded(const std::string& id, std::unique_ptr<Engine> engine, text::ChatFormat fmt);

    AcquireResult acquire(std::string_view id, CancelToken cancel = {});
    AcquireResult try_acquire_ready(std::string_view id);
    SlotPin pin_slot(std::string_view id, bool ready_only = true) const noexcept;
    bool is_ready(std::string_view id) const noexcept;
    bool has_model(std::string_view id) const noexcept;
    bool serves(std::string_view name) const;
    bool has_single_name() const;
    std::size_t catalog_size() const noexcept;
    std::string default_model_id() const;
    std::vector<ModelSnapshot> list() const;
    std::optional<ModelSnapshot> find(std::string_view id) const;
    std::optional<MemoryMap> memory_map(std::string_view id) const;

    RouterResult load(std::string_view id, CancelToken cancel = {});
    RouterResult unload(std::string_view id, CancelToken cancel = {},
                        std::optional<double> timeout_s = std::nullopt);
    RouterResult sleep(std::string_view id, CancelToken cancel = {},
                       std::optional<double> timeout_s = std::nullopt);
    RouterResult wake(std::string_view id, CancelToken cancel = {});
    RouterResult clear_caches(std::string_view id = {}, tier::TierMask mask = tier::TierMask::all,
                              CancelToken cancel = {},
                              std::optional<double> timeout_s = std::nullopt);
    RouterResult force_park_caches(std::string_view id = {}, std::size_t* parked_out = nullptr,
                                   CancelToken cancel = {},
                                   std::optional<double> timeout_s = std::nullopt);
    RouterResult reload_with_loras(std::string_view id, std::vector<LoraAdapterSpec> loras,
                                   CancelToken cancel = {},
                                   std::optional<double> timeout_s = std::nullopt);
    RouterResult mutate_loras(
        std::string_view id,
        const std::function<RouterResult(std::vector<LoraAdapterSpec>&)>& mutator,
        CancelToken cancel = {}, std::optional<double> timeout_s = std::nullopt);
    std::vector<LoraAdapterSpec> configured_loras(std::string_view id) const;

    bool cancel_request(std::string_view id, CancelReason reason = CancelReason::admin_cancel);
    void cancel_all_requests(CancelReason reason = CancelReason::shutdown) noexcept;
    std::vector<JobSnapshot> in_flight_requests() const;

    void set_max_queue(int max_queue) noexcept;
    int max_queue() const noexcept { return max_queue_.load(std::memory_order_acquire); }
    int active_max_batch() const noexcept;
    int effective_max_batch() const noexcept;
    bool set_max_batch_limit(int max_batch) noexcept;

    int ready_count() const noexcept;
    bool has_unhealthy_model() const noexcept;
    bool all_models_failed() const noexcept;
    std::size_t parked_bytes() const noexcept {
        return parked_total_bytes_.load(std::memory_order_acquire);
    }

    void begin_drain() noexcept;
    void close() noexcept;

  private:
    struct TransparentStringHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
        std::size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    struct PendingSwapScope;
    struct OpScope;

    std::shared_ptr<ModelSlot> find_slot_locked(std::string_view id) const noexcept;
    std::vector<SlotPin> pin_all_slots(bool ready_only) const;
    bool try_reserve_ram_park_locked(std::size_t vram_bytes, std::size_t avail_bytes) noexcept;
    void unreserve_ram_park_locked(std::size_t bytes) noexcept;
    bool commit_parked_slot(const std::shared_ptr<ModelSlot>& slot,
                            std::shared_ptr<ModelHandle>& handle, std::size_t vram_bytes,
                            std::size_t reserved) noexcept;
    void release_parked_bytes_locked(std::size_t bytes) noexcept;
    void finish_unload_after_destroy(const std::shared_ptr<ModelSlot>& slot,
                                     std::shared_ptr<ModelHandle>& handle,
                                     std::size_t reserved_bytes = 0) noexcept;
    RouterResult detach_drained_handle(const std::shared_ptr<ModelSlot>& slot, CancelToken cancel,
                                       std::optional<double> timeout_s, bool abort_on_drain,
                                       std::optional<ModelState> next_state,
                                       std::shared_ptr<ModelHandle>& handle_out);
    std::shared_ptr<ModelHandle> build_handle(const ModelSpec& spec, int64_t created,
                                              std::unique_ptr<Engine> engine,
                                              text::ChatFormat fmt) const;
    std::shared_ptr<ModelSlot> find_served_locked(std::string_view name) const;
    bool has_conflicting_pending_swap_locked(const ModelSlot& slot) const;
    int active_resident_count_locked() const noexcept;
    bool cards_busy_locked(const std::vector<int>& devices, std::string_view self_id) const;
    bool plan_victims_locked(const std::shared_ptr<ModelSlot>& target,
                             std::vector<std::shared_ptr<ModelSlot>>& victims_out);
    RouterResult wait_slot_drained(const std::shared_ptr<ModelSlot>& slot, CancelToken cancel = {},
                                   std::optional<double> timeout_s = std::nullopt);
    RouterResult evict_or_park_victim(const std::shared_ptr<ModelSlot>& victim, bool force_unload,
                                      CancelToken cancel = {},
                                      std::optional<double> timeout_s = std::nullopt);
    void wake_all_slot_drains_locked() noexcept;
    void watchdog_loop();
    std::size_t current_mem_avail_bytes() const noexcept;
    RouterResult for_each_ready_handle(std::string_view id,
                                       const std::function<void(ModelHandle&)>& fn,
                                       CancelToken cancel = {},
                                       std::optional<double> timeout_s = std::nullopt);
    RouterResult reload_with_loras_serialized(const std::shared_ptr<ModelSlot>& slot,
                                              std::vector<LoraAdapterSpec> loras,
                                              CancelToken cancel = {},
                                              std::optional<double> timeout_s = std::nullopt);
    void apply_max_batch_override(Engine& engine) const noexcept;

    RouterOptions opts_;
    ModelLoaderFn factory_;
    bool supports_vmm_park_ = false;
    mutable std::mutex router_mu_;
    std::mutex lora_names_mu_;
    std::shared_ptr<std::condition_variable> router_cv_;
    std::condition_variable ops_cv_;
    std::vector<std::shared_ptr<ModelSlot>> catalog_;
    std::unordered_map<std::string, std::shared_ptr<ModelSlot>, TransparentStringHash,
                       std::equal_to<>>
        by_id_;
    std::unordered_map<int, std::string> card_owner_;
    std::unordered_map<std::string, int> pending_swaps_;
    uint64_t lru_clock_ = 0;
    std::size_t ram_park_reserved_bytes_ = 0;
    std::atomic<int> max_queue_{64};
    std::atomic<int> max_batch_override_{0};
    std::atomic<std::size_t> parked_total_bytes_{0};
    std::atomic<bool> drain_abort_{false};
    int in_flight_ops_ = 0;
    bool draining_ = false;
    bool closing_ = false;
    bool closed_ = false;

    std::mutex watchdog_mu_;
    std::condition_variable watchdog_cv_;
    bool stop_watchdog_ = false;
    std::thread watchdog_thread_;
};

}  // namespace seppia::serve

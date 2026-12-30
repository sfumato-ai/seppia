#pragma once

#include "core/os.h"
#include "core/string_map.h"
#include "engine/scheduler.h"
#include "seppia/engine.h"
#include "seppia/function_ref.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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
#include <unordered_map>
#include <vector>

namespace seppia::serve {

using engine::Clock;

constexpr double k_max_router_timeout_s = 86400.0;

inline Clock::duration clamp_timeout_duration(double seconds) noexcept {
    if (!std::isfinite(seconds) || seconds <= 0.0) return Clock::duration::zero();
    const double clamped = std::min(seconds, k_max_router_timeout_s);
    const auto us = static_cast<int64_t>(clamped * 1000000.0);
    return std::chrono::duration_cast<Clock::duration>(std::chrono::microseconds(us));
}

enum class ModelPhase : uint8_t {
    unloaded,
    loading,
    ready,
    draining,
    parked,
};

constexpr std::string_view name_of(ModelPhase phase) noexcept {
    switch (phase) {
        case ModelPhase::unloaded: return "unloaded";
        case ModelPhase::loading: return "loading";
        case ModelPhase::ready: return "ready";
        case ModelPhase::draining: return "draining";
        case ModelPhase::parked: return "parked";
    }
    return "unknown";
}

enum class DrainMode : uint8_t {
    unload,
    park,
    reload,
};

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

struct RouterStatus {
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
    std::shared_ptr<const std::atomic<std::size_t>> mem_avail_override;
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
    std::shared_ptr<engine::Scheduler> scheduler;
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
            std::shared_ptr<engine::Scheduler> scheduler) noexcept;
    ~SlotPin() noexcept;

    SlotPin(const SlotPin&) = delete;
    SlotPin& operator=(const SlotPin&) = delete;
    SlotPin(SlotPin&& other) noexcept;
    SlotPin& operator=(SlotPin&& other) noexcept;

    explicit operator bool() const noexcept { return handle_ != nullptr; }
    const std::shared_ptr<ModelHandle>& handle() const noexcept { return handle_; }
    const std::shared_ptr<engine::Scheduler>& scheduler() const noexcept { return scheduler_; }

    void release() noexcept;

  private:
    friend class ModelRouter;
    static SlotPin pin_locked(const std::shared_ptr<ModelSlot>& slot, bool ready_only,
                              bool router_closing) noexcept;

    std::shared_ptr<ModelSlot> slot_;
    std::shared_ptr<ModelHandle> handle_;
    std::shared_ptr<engine::Scheduler> scheduler_;
};

struct ModelAcquire {
    ModelPin pin;
    RouterStatus status;
};

struct ModelSnapshot {
    std::string id;
    std::vector<std::string> loras;
    ModelPhase phase = ModelPhase::unloaded;
    std::vector<int> device_indices;
    int max_model_len = 0;
    int64_t created = 0;
    Sampling sampling_defaults{};
    bool has_vision = false;
    bool is_healthy = true;
    vision::GridSpec vision_grid{};
    int active_pins = 0;
    std::size_t parked_bytes = 0;
    engine::SchedulerStats queue{};
    std::optional<LiveStats> live;
};

void validate_router_options(std::vector<ModelSpec>& specs, const RouterOptions& opts,
                             bool supports_vmm_park = os::supports_vmm_ram_parking());

// Lock-order race/deadlock fence: stop_mu -> drain_mu -> slot->lora_mu -> router_mu_ -> slot->mu -> loop_mu_ -> kv_pool_mu_ -> tier_mu_.
class ModelRouter {
  public:
    ModelRouter(std::vector<ModelSpec> specs, RouterOptions options = {},
                ModelLoaderFn load_model = {});
    ~ModelRouter() noexcept;

    ModelRouter(const ModelRouter&) = delete;
    ModelRouter& operator=(const ModelRouter&) = delete;

    void adopt_loaded(const std::string& id, std::unique_ptr<Engine> engine, text::ChatFormat fmt);

    ModelAcquire acquire(std::string_view id, CancelToken cancel = {});
    ModelAcquire try_acquire_ready(std::string_view id);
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

    RouterStatus load(std::string_view id, CancelToken cancel = {});
    RouterStatus unload(std::string_view id, CancelToken cancel = {},
                        std::optional<double> timeout_s = std::nullopt);
    RouterStatus sleep(std::string_view id, CancelToken cancel = {},
                       std::optional<double> timeout_s = std::nullopt);
    RouterStatus wake(std::string_view id, CancelToken cancel = {});
    RouterStatus clear_caches(std::string_view id = {}, tier::TierMask mask = tier::TierMask::all,
                              CancelToken cancel = {},
                              std::optional<double> timeout_s = std::nullopt);
    RouterStatus force_park_caches(std::string_view id = {}, std::size_t* parked_out = nullptr,
                                   CancelToken cancel = {},
                                   std::optional<double> timeout_s = std::nullopt);
    RouterStatus reload_with_loras(std::string_view id, std::vector<LoraAdapterSpec> loras,
                                   CancelToken cancel = {},
                                   std::optional<double> timeout_s = std::nullopt);
    RouterStatus add_lora(std::string_view id, LoraAdapterSpec adapter,
                          std::size_t max_adapters = 4, bool* duplicate_out = nullptr,
                          FunctionRef<bool(std::filesystem::path&, int&, std::string&)>
                              revalidate_path = {},
                          int* revalidate_status_out = nullptr, CancelToken cancel = {},
                          std::optional<double> timeout_s = std::nullopt);
    RouterStatus remove_lora(std::string_view id, std::string_view adapter_id,
                             bool* missing_out = nullptr, CancelToken cancel = {},
                             std::optional<double> timeout_s = std::nullopt);
    std::vector<LoraAdapterSpec> configured_loras(std::string_view id) const;

    bool cancel_request(std::string_view id, CancelReason reason = CancelReason::admin_cancel);
    void cancel_all_requests(CancelReason reason = CancelReason::shutdown) noexcept;
    std::vector<engine::JobSnapshot> in_flight_requests() const;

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

    void start_drain() noexcept;
    void close() noexcept;

  private:
    struct PendingSwapScope;
    struct OpScope;

    std::shared_ptr<ModelSlot> find_slot_locked(std::string_view id) const noexcept;
    std::vector<SlotPin> pin_all_slots(bool ready_only) const;
    template <class Fn>
    void for_each_pinned_slot(bool ready_only, Fn&& fn) const;
    template <class Fn>
    RouterStatus for_each_drained_ready_slot(std::string_view id, CancelToken cancel,
                                             std::optional<double> timeout_s, Fn&& fn);
    bool try_reserve_ram_park_locked(std::size_t vram_bytes, std::size_t avail_bytes) noexcept;
    void unreserve_ram_park_locked(std::size_t bytes) noexcept;
    void free_parked_bytes_locked(std::size_t bytes) noexcept;
    void reset_unloaded_locked(ModelSlot& slot, std::size_t free_reserved_bytes = 0) noexcept;
    bool commit_parked_slot(const std::shared_ptr<ModelSlot>& slot,
                            std::shared_ptr<ModelHandle>& handle, std::size_t vram_bytes,
                            std::size_t reserved) noexcept;
    void complete_unload(const std::shared_ptr<ModelSlot>& slot,
                         std::shared_ptr<ModelHandle>& handle,
                         std::size_t reserved_bytes = 0) noexcept;
    RouterStatus drain_and_detach_slot(const std::shared_ptr<ModelSlot>& slot, DrainMode mode,
                                       CancelToken cancel, std::optional<double> timeout_s,
                                       std::shared_ptr<ModelHandle>& handle_out,
                                       bool restore_ready_on_fail = true);
    std::shared_ptr<ModelHandle> make_handle(const ModelSpec& spec, int64_t created,
                                             std::unique_ptr<Engine> engine,
                                             text::ChatFormat fmt) const;
    std::shared_ptr<ModelHandle> open_spec_handle(const ModelSpec& spec, int64_t created) const;
    RouterStatus open_and_commit_slot(const std::shared_ptr<ModelSlot>& slot,
                                      const ModelSpec& spec,
                                      std::optional<std::vector<LoraAdapterSpec>> commit_loras,
                                      bool pin_busy, ModelPin* out_pin);
    std::shared_ptr<ModelSlot> find_served_locked(std::string_view name) const;
    bool has_conflicting_pending_swap_locked(const ModelSlot& slot) const;
    int active_resident_count_locked() const noexcept;
    bool cards_busy_locked(const std::vector<int>& devices, std::string_view self_id) const;
    bool plan_victims_locked(const std::shared_ptr<ModelSlot>& target,
                             std::vector<std::shared_ptr<ModelSlot>>& victims_out);
    RouterStatus wait_slot_drained(const std::shared_ptr<ModelSlot>& slot, CancelToken cancel = {},
                                   std::optional<double> timeout_s = std::nullopt);
    RouterStatus evict_or_park_victim(const std::shared_ptr<ModelSlot>& victim, DrainMode mode,
                                      CancelToken cancel = {},
                                      std::optional<double> timeout_s = std::nullopt,
                                      bool restore_ready_on_fail = true);
    void wake_all_slot_drains_locked() noexcept;
    void watchdog_loop();
    std::size_t mem_avail_bytes() const noexcept;
    RouterStatus reload_with_loras_serialized(const std::shared_ptr<ModelSlot>& slot,
                                              std::vector<LoraAdapterSpec> loras,
                                              CancelToken cancel = {},
                                              std::optional<double> timeout_s = std::nullopt);
    void apply_max_batch_override(Engine& engine) const noexcept;

    RouterOptions opts_;
    ModelLoaderFn load_model_;
    bool supports_vmm_park_ = false;
    mutable std::mutex router_mu_;
    std::mutex lora_names_mu_;
    std::shared_ptr<std::condition_variable> router_cv_;
    std::condition_variable ops_cv_;
    std::vector<std::shared_ptr<ModelSlot>> catalog_;
    StringMap<std::shared_ptr<ModelSlot>> by_id_;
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

#include "serve/router.h"

#include "core/log.h"
#include "core/perf.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <exception>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace seppia::serve {
namespace {

struct BoundHandle {
    std::shared_ptr<ModelHandle> handle;
    std::shared_ptr<Scheduler> scheduler;
};

template <class Slots>
std::vector<BoundHandle> snapshot_bound_handles_locked(const Slots& catalog) {
    std::vector<BoundHandle> out;
    out.reserve(catalog.size());
    for (const auto& s : catalog) {
        if (s->handle && s->handle->scheduler) {
            out.push_back(BoundHandle{s->handle, s->handle->scheduler});
        }
    }
    return out;
}

}  // namespace

struct ModelSlot {
    std::string id;
    ModelSpec spec;
    ModelState state = ModelState::unloaded;
    uint64_t last_used_tick = 0;
    std::size_t parked_bytes = 0;
    int64_t created = 0;
    std::string last_error;
    uint64_t error_epoch = 0;
    std::shared_ptr<ModelHandle> handle;

    mutable std::mutex lora_mu;
    mutable std::mutex mu;
    std::condition_variable drain_cv;
    int busy = 0;
};

ModelHandle::ModelHandle(std::string model_id_in, std::vector<int> devices_in, int max_len_in,
                         int64_t created_in, Sampling sampling_in,
                         std::unique_ptr<Engine> engine_in, text::ChatFormat fmt_in, int max_queue)
    : model_id(std::move(model_id_in)),
      device_indices(std::move(devices_in)),
      max_model_len(max_len_in > 0 ? std::min(max_len_in, engine_in->max_ctx_tokens())
                                   : engine_in->max_ctx_tokens()),
      created(created_in),
      sampling_defaults(std::move(sampling_in)),
      engine(std::move(engine_in)),
      fmt(std::move(fmt_in)),
      grammar(fmt),
      scheduler(std::make_shared<Scheduler>(*engine, fmt.stop_ids(), max_queue)) {}

ModelHandle::~ModelHandle() {
    if (scheduler) scheduler->close();
}

ModelLease::ModelLease(std::shared_ptr<ModelSlot> slot,
                       std::shared_ptr<ModelHandle> handle) noexcept
    : slot_(std::move(slot)), handle_(std::move(handle)) {}

ModelLease::~ModelLease() noexcept { release(); }

ModelLease::ModelLease(ModelLease&& other) noexcept
    : slot_(std::move(other.slot_)), handle_(std::move(other.handle_)) {}

ModelLease& ModelLease::operator=(ModelLease&& other) noexcept {
    if (this != &other) {
        release();
        slot_ = std::move(other.slot_);
        handle_ = std::move(other.handle_);
    }
    return *this;
}

void ModelLease::release() noexcept {
    if (!slot_) return;
    handle_.reset();
    bool notify = false;
    {
        // Level 2 lock only: never acquire router_mu_ inside ~ModelLease to prevent inversion.
        std::lock_guard lk(slot_->mu);
        if (slot_->busy > 0) --slot_->busy;
        notify = (slot_->busy == 0);
    }
    if (notify) slot_->drain_cv.notify_all();
    slot_.reset();
}

void validate_router_options(std::vector<ModelSpec>& specs, const RouterOptions& opts,
                             bool supports_vmm_park) {
    if (opts.max_loaded_models < 1) {
        throw std::invalid_argument("--max-loaded-models must be >= 1");
    }
    if (opts.max_queue_per_model < 0) {
        throw std::invalid_argument("--max-queue must be >= 0");
    }
    if (!(opts.queue_timeout_s > 0.0) || !std::isfinite(opts.queue_timeout_s)) {
        throw std::invalid_argument("--queue-timeout-s must be > 0");
    }
    if (opts.ram_park_budget_bytes > 0 && !supports_vmm_park) {
        throw std::invalid_argument(
            "--model-cache VMM RAM parking is only supported on Linux (unsupported on Windows WDDM)");
    }
    std::unordered_set<std::string> seen_ids;
    for (ModelSpec& spec : specs) {
        if (spec.id.empty()) {
            throw std::invalid_argument("model catalog entry requires non-empty id");
        }
        if (!seen_ids.insert(spec.id).second) {
            throw std::invalid_argument("duplicate model id in catalog: " + spec.id);
        }
        if (spec.device_indices.empty()) {
            throw std::invalid_argument("model '" + spec.id + "' requires at least one device index");
        }
        if (spec.device_indices.size() > 1) {
            throw std::invalid_argument("model '" + spec.id +
                                        "': multi-GPU tensor parallelism is not supported yet");
        }
        if (spec.device_indices[0] < 0) {
            throw std::invalid_argument("model '" + spec.id + "' has negative device index");
        }
        spec.engine_options.device_index = spec.device_indices[0];
    }
}

struct ModelRouter::PendingSwapGuard {
    ModelRouter& router;
    std::string id;
    bool active = false;

    PendingSwapGuard(ModelRouter& r, std::string model_id) : router(r), id(std::move(model_id)) {}

    void register_locked() {
        if (!active) {
            ++router.pending_swaps_[id];
            active = true;
        }
    }

    ~PendingSwapGuard() noexcept {
        if (!active) return;
        {
            std::lock_guard lk(router.router_mu_);
            if (const auto it = router.pending_swaps_.find(id); it != router.pending_swaps_.end()) {
                if (--it->second <= 0) router.pending_swaps_.erase(it);
            }
        }
        router.router_cv_.notify_all();
    }
};

ModelRouter::ModelRouter(std::vector<ModelSpec> specs, RouterOptions options, ModelFactory factory)
    : opts_(std::move(options)),
      factory_(std::move(factory)),
      supports_vmm_park_(os::supports_vmm_ram_parking()),
      max_queue_(std::max(0, opts_.max_queue_per_model)) {
    validate_router_options(specs, opts_, supports_vmm_park_);
    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    catalog_.reserve(specs.size());
    for (ModelSpec& spec : specs) {
        auto slot = std::make_shared<ModelSlot>();
        slot->id = spec.id;
        slot->spec = std::move(spec);
        slot->created = now;
        by_id_.emplace(slot->id, slot);
        catalog_.push_back(std::move(slot));
    }
    if (opts_.ram_park_budget_bytes > 0 && opts_.park_monitor_interval_ms > 0) {
        watchdog_thread_ = std::thread([this] { watchdog_loop(); });
    }
}

ModelRouter::~ModelRouter() noexcept { close(); }

void ModelRouter::apply_max_batch_override(Engine& engine) const noexcept {
    const int override_limit = max_batch_override_.load(std::memory_order_acquire);
    if (override_limit <= 0) return;
    const int clamped = std::min(override_limit, std::max(1, engine.max_batch()));
    (void)engine.set_max_batch_limit(clamped);
}

void ModelRouter::adopt_loaded(const std::string& id, std::unique_ptr<Engine> engine,
                               text::ChatFormat fmt) {
    if (!engine) throw std::invalid_argument("ModelRouter::adopt_loaded: engine is null");
    std::lock_guard lk(router_mu_);
    apply_max_batch_override(*engine);
    auto slot = find_slot_locked(id);
    if (!slot) throw std::invalid_argument("ModelRouter::adopt_loaded: unknown model " + id);
    auto handle = std::make_shared<ModelHandle>(
        slot->id, slot->spec.device_indices, slot->spec.max_model_len, slot->created,
        slot->spec.sampling_defaults, std::move(engine), std::move(fmt),
        max_queue_.load(std::memory_order_acquire));
    for (int dev : slot->spec.device_indices) card_owner_[dev] = slot->id;
    slot->handle = std::move(handle);
    slot->state = ModelState::ready;
    slot->last_used_tick = ++lru_clock_;
    router_cv_.notify_all();
}

std::shared_ptr<ModelSlot> ModelRouter::find_slot_locked(std::string_view id) const {
    if (id.empty() && catalog_.size() == 1) return catalog_[0];
    const auto it = by_id_.find(std::string(id));
    return it == by_id_.end() ? nullptr : it->second;
}

bool ModelRouter::has_conflicting_pending_swap_locked(const ModelSlot& slot) const {
    if (pending_swaps_.empty()) return false;
    const bool at_capacity = active_resident_count_locked() >= opts_.max_loaded_models;
    for (const auto& [other_id, count] : pending_swaps_) {
        if (count <= 0 || other_id == slot.id) continue;
        const auto it = by_id_.find(other_id);
        if (it == by_id_.end()) continue;
        if (it->second->state == ModelState::ready) continue;
        if (at_capacity) return true;
        for (int dev : it->second->spec.device_indices) {
            if (std::find(slot.spec.device_indices.begin(), slot.spec.device_indices.end(), dev) !=
                slot.spec.device_indices.end()) {
                return true;
            }
        }
    }
    return false;
}

int ModelRouter::active_resident_count_locked() const noexcept {
    int n = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready || s->state == ModelState::loading ||
            s->state == ModelState::draining) {
            ++n;
        }
    }
    return n;
}

bool ModelRouter::cards_busy_locked(const std::vector<int>& devices,
                                    std::string_view self_id) const {
    for (int dev : devices) {
        const auto it = card_owner_.find(dev);
        if (it == card_owner_.end() || it->second == self_id) continue;
        const auto sit = by_id_.find(it->second);
        if (sit == by_id_.end()) continue;
        if (sit->second->state == ModelState::loading ||
            sit->second->state == ModelState::draining) {
            return true;
        }
    }
    return false;
}

bool ModelRouter::plan_victims_locked(const std::shared_ptr<ModelSlot>& target,
                                      std::vector<std::shared_ptr<ModelSlot>>& victims_out) {
    victims_out.clear();
    if (cards_busy_locked(target->spec.device_indices, target->id)) return false;

    auto is_idle = [](const ModelSlot& s) {
        std::lock_guard lk(s.mu);
        return s.busy == 0;
    };

    std::unordered_set<std::string> picked;
    for (int dev : target->spec.device_indices) {
        const auto it = card_owner_.find(dev);
        if (it == card_owner_.end() || it->second == target->id) continue;
        const auto sit = by_id_.find(it->second);
        if (sit == by_id_.end()) continue;
        if (sit->second->state != ModelState::ready || !is_idle(*sit->second)) return false;
        if (picked.insert(sit->second->id).second) victims_out.push_back(sit->second);
    }

    int projected = active_resident_count_locked() - static_cast<int>(victims_out.size());
    while (projected >= opts_.max_loaded_models) {
        std::shared_ptr<ModelSlot> oldest;
        for (const auto& s : catalog_) {
            if (s->id == target->id || s->state != ModelState::ready || picked.contains(s->id) ||
                !is_idle(*s)) {
                continue;
            }
            if (!oldest || s->last_used_tick < oldest->last_used_tick) oldest = s;
        }
        if (!oldest) return false;
        picked.insert(oldest->id);
        victims_out.push_back(std::move(oldest));
        --projected;
    }
    return true;
}

void ModelRouter::wait_slot_drained(const std::shared_ptr<ModelSlot>& slot) {
    std::unique_lock lk(slot->mu);
    slot->drain_cv.wait(lk, [&] { return slot->busy == 0; });
}

void ModelRouter::evict_or_park_victim(const std::shared_ptr<ModelSlot>& victim,
                                       bool force_unload) {
    wait_slot_drained(victim);

    std::shared_ptr<ModelHandle> handle;
    std::shared_ptr<Scheduler> sched;
    {
        std::lock_guard lk(router_mu_);
        handle = victim->handle;
        sched = handle ? handle->scheduler : nullptr;
    }
    if (!handle) {
        std::lock_guard lk(router_mu_);
        for (int dev : victim->spec.device_indices) {
            if (const auto it = card_owner_.find(dev);
                it != card_owner_.end() && it->second == victim->id) {
                card_owner_.erase(it);
            }
        }
        victim->state = ModelState::unloaded;
        router_cv_.notify_all();
        return;
    }

    bool parked = false;
    std::size_t vram_bytes = 0;
    if (!force_unload && opts_.ram_park_budget_bytes > 0 && supports_vmm_park_) {
        vram_bytes = handle->engine->resident_vram_bytes();
        const std::size_t cur_parked = parked_total_bytes_.load(std::memory_order_acquire);
        const std::size_t avail = current_mem_avail_bytes();
        if (vram_bytes > 0 && cur_parked + vram_bytes <= opts_.ram_park_budget_bytes &&
            avail >= opts_.ram_floor_bytes + vram_bytes) {
            if (sched) sched->close();
            if (handle->engine->sleep_to_ram(opts_.ram_floor_bytes)) {
                parked = true;
            }
        }
    }

    if (parked) {
        std::shared_ptr<Scheduler> old_sched;
        {
            std::lock_guard lk(router_mu_);
            for (int dev : victim->spec.device_indices) {
                if (const auto it = card_owner_.find(dev);
                    it != card_owner_.end() && it->second == victim->id) {
                    card_owner_.erase(it);
                }
            }
            old_sched = std::move(handle->scheduler);
            victim->parked_bytes = vram_bytes;
            parked_total_bytes_.fetch_add(vram_bytes, std::memory_order_acq_rel);
            victim->state = ModelState::parked;
            router_cv_.notify_all();
        }
        return;
    }

    std::shared_ptr<ModelHandle> to_destroy;
    std::shared_ptr<Scheduler> old_sched;
    {
        std::lock_guard lk(router_mu_);
        to_destroy = std::move(victim->handle);
        if (to_destroy) old_sched = std::move(to_destroy->scheduler);
        for (int dev : victim->spec.device_indices) {
            if (const auto it = card_owner_.find(dev);
                it != card_owner_.end() && it->second == victim->id) {
                card_owner_.erase(it);
            }
        }
        victim->parked_bytes = 0;
    }
    if (old_sched) old_sched->close();
    old_sched.reset();
    sched.reset();
    handle.reset();
    to_destroy.reset();

    {
        std::lock_guard lk(router_mu_);
        victim->state = ModelState::unloaded;
    }
    router_cv_.notify_all();
}

AcquireResult ModelRouter::acquire(std::string_view id, CancelToken cancel) {
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                             std::chrono::duration<double>(opts_.queue_timeout_s));
    std::shared_ptr<ModelSlot> target;
    uint64_t entry_error_epoch = 0;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closed_) {
            return {{}, {RouterError::server_draining, "server is draining"}};
        }
        target = find_slot_locked(id);
        if (!target) {
            return {{}, {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"}};
        }
        entry_error_epoch = target->error_epoch;
        if (target->state == ModelState::ready && !has_conflicting_pending_swap_locked(*target)) {
            target->last_used_tick = ++lru_clock_;
            std::lock_guard slot_lk(target->mu);
            ++target->busy;
            return {ModelLease(target, target->handle), {RouterError::none, {}}};
        }
    }

    PendingSwapGuard swap_guard(*this, target->id);
    for (;;) {
        std::vector<std::shared_ptr<ModelSlot>> victims;
        bool need_load = false;
        bool was_parked = false;
        std::shared_ptr<ModelHandle> parked_handle;

        {
            std::unique_lock lk(router_mu_);
            if (draining_ || closed_) {
                return {{}, {RouterError::server_draining, "server is draining"}};
            }
            if (cancel.is_requested()) {
                return {{}, {RouterError::queue_timeout, "request cancelled while waiting for model"}};
            }
            if (target->state == ModelState::ready) {
                if (!has_conflicting_pending_swap_locked(*target)) {
                    target->last_used_tick = ++lru_clock_;
                    std::lock_guard slot_lk(target->mu);
                    ++target->busy;
                    return {ModelLease(target, target->handle), {RouterError::none, {}}};
                }
            } else if (target->state == ModelState::unloaded ||
                       target->state == ModelState::parked) {
                swap_guard.register_locked();
                if (plan_victims_locked(target, victims)) {
                    was_parked = (target->state == ModelState::parked);
                    if (was_parked) {
                        parked_handle = std::move(target->handle);
                        const std::size_t pb = target->parked_bytes;
                        target->parked_bytes = 0;
                        parked_total_bytes_.fetch_sub(pb, std::memory_order_acq_rel);
                    }
                    for (const auto& v : victims) v->state = ModelState::draining;
                    target->state = ModelState::loading;
                    target->last_error.clear();
                    for (int dev : target->spec.device_indices) card_owner_[dev] = target->id;
                    need_load = true;
                }
            } else {
                swap_guard.register_locked();
            }

            if (!need_load) {
                if (Clock::now() >= deadline) {
                    return {{},
                            {RouterError::queue_timeout,
                             "timed out waiting for model '" + target->id + "'"}};
                }
                const auto wait_until =
                    std::min(deadline, Clock::now() + std::chrono::milliseconds(5));
                router_cv_.wait_until(lk, wait_until);
                if (target->state == ModelState::unloaded && !target->last_error.empty() &&
                    target->error_epoch > entry_error_epoch) {
                    return {{}, {RouterError::load_failed, target->last_error}};
                }
                continue;
            }
        }

        for (const auto& victim : victims) {
            evict_or_park_victim(victim, false);
        }

        std::shared_ptr<ModelHandle> committed;
        std::shared_ptr<Scheduler> woken_sched;
        std::string load_err;
        try {
            if (was_parked && parked_handle && parked_handle->engine) {
                if (parked_handle->engine->wake_from_ram()) {
                    apply_max_batch_override(*parked_handle->engine);
                    woken_sched = std::make_shared<Scheduler>(
                        *parked_handle->engine, parked_handle->fmt.stop_ids(),
                        max_queue_.load(std::memory_order_acquire));
                    committed = std::move(parked_handle);
                } else {
                    parked_handle.reset();
                }
            }
            if (!committed) {
                if (!factory_) {
                    throw std::runtime_error("no model factory configured for '" + target->id + "'");
                }
                LoadedModel loaded = factory_(target->spec);
                if (!loaded.engine) {
                    throw std::runtime_error("model factory returned null engine for '" + target->id + "'");
                }
                apply_max_batch_override(*loaded.engine);
                committed = std::make_shared<ModelHandle>(
                    target->id, target->spec.device_indices, target->spec.max_model_len,
                    target->created, target->spec.sampling_defaults, std::move(loaded.engine),
                    std::move(loaded.fmt), max_queue_.load(std::memory_order_acquire));
            }
        } catch (const std::exception& e) {
            load_err = e.what();
        } catch (...) {
            load_err = "unknown error loading model";
        }

        std::shared_ptr<Scheduler> old_sched;
        {
            std::unique_lock lk(router_mu_);
            if (committed && !draining_ && !closed_) {
                if (committed->engine) apply_max_batch_override(*committed->engine);
                if (woken_sched) old_sched = std::exchange(committed->scheduler, std::move(woken_sched));
                target->handle = committed;
                target->parked_bytes = 0;
                target->state = ModelState::ready;
                target->last_used_tick = ++lru_clock_;
                target->last_error.clear();
                std::lock_guard slot_lk(target->mu);
                ++target->busy;
                router_cv_.notify_all();
                lk.unlock();
                old_sched.reset();
                return {ModelLease(target, std::move(committed)), {RouterError::none, {}}};
            }
            for (int dev : target->spec.device_indices) {
                if (const auto it = card_owner_.find(dev);
                    it != card_owner_.end() && it->second == target->id) {
                    card_owner_.erase(it);
                }
            }
            target->handle.reset();
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
            target->last_error = load_err.empty() ? "server is draining" : load_err;
            ++target->error_epoch;
            router_cv_.notify_all();
        }
        if (woken_sched) {
            woken_sched->close();
            woken_sched.reset();
        }
        if (committed) {
            if (committed->scheduler) committed->scheduler->close();
            committed.reset();
        }
        if (!load_err.empty()) {
            return {{}, {RouterError::load_failed, load_err}};
        }
        return {{}, {RouterError::server_draining, "server is draining"}};
    }
}

bool ModelRouter::is_ready(std::string_view id) const noexcept {
    std::lock_guard lk(router_mu_);
    const auto slot = find_slot_locked(id);
    return slot != nullptr && slot->state == ModelState::ready;
}

bool ModelRouter::has_model(std::string_view id) const noexcept {
    std::lock_guard lk(router_mu_);
    return find_slot_locked(id) != nullptr;
}

std::size_t ModelRouter::catalog_size() const noexcept {
    std::lock_guard lk(router_mu_);
    return catalog_.size();
}

std::string ModelRouter::default_model_id() const {
    std::lock_guard lk(router_mu_);
    return catalog_.empty() ? std::string{} : catalog_[0]->id;
}

std::vector<ModelSnapshot> ModelRouter::list() const {
    struct RawSlot {
        std::shared_ptr<ModelSlot> slot;
        ModelState state;
        std::size_t parked_bytes;
        std::shared_ptr<ModelHandle> handle;
        std::shared_ptr<Scheduler> scheduler;
    };
    std::vector<RawSlot> raw;
    {
        std::lock_guard lk(router_mu_);
        raw.reserve(catalog_.size());
        for (const auto& s : catalog_) {
            raw.push_back(RawSlot{s, s->state, s->parked_bytes, s->handle,
                                  s->handle ? s->handle->scheduler : nullptr});
        }
    }
    std::vector<ModelSnapshot> out;
    out.reserve(raw.size());
    for (const RawSlot& r : raw) {
        ModelSnapshot snap{};
        snap.id = r.slot->id;
        snap.state = r.state;
        snap.device_indices = r.slot->spec.device_indices;
        snap.max_model_len = r.handle ? r.handle->max_model_len : r.slot->spec.max_model_len;
        snap.created = r.slot->created;
        snap.sampling_defaults = r.slot->spec.sampling_defaults;
        snap.has_vision = r.handle && r.handle->engine ? r.handle->engine->has_vision() : false;
        snap.is_healthy = r.handle && r.handle->engine ? r.handle->engine->is_healthy() : true;
        snap.vision_grid = r.handle && r.handle->engine ? r.handle->engine->vision_grid()
                                                        : image::GridSpec{};
        snap.parked_bytes = r.parked_bytes;
        {
            std::lock_guard slk(r.slot->mu);
            snap.active_leases = r.slot->busy;
        }
        if (r.handle && r.state == ModelState::ready) {
            if (r.scheduler) snap.queue = r.scheduler->stats();
            if (r.handle->engine) snap.live = r.handle->engine->live_stats();
        }
        out.push_back(std::move(snap));
    }
    return out;
}

std::optional<ModelSnapshot> ModelRouter::find(std::string_view id) const {
    for (ModelSnapshot& snap : list()) {
        if (snap.id == id) return std::move(snap);
    }
    return std::nullopt;
}

std::optional<MemoryMap> ModelRouter::memory_map(std::string_view id) const {
    std::shared_ptr<ModelHandle> handle;
    {
        std::lock_guard lk(router_mu_);
        for (const auto& s : catalog_) {
            if (s->id == id && s->state == ModelState::ready && s->handle && s->handle->engine) {
                handle = s->handle;
                break;
            }
        }
    }
    if (!handle || !handle->engine) return std::nullopt;
    return handle->engine->memory_map();
}

RouterResult ModelRouter::load(std::string_view id) {
    AcquireResult r = acquire(id);
    return r.status;
}

RouterResult ModelRouter::unload(std::string_view id) {
    std::shared_ptr<ModelSlot> target;
    std::shared_ptr<ModelHandle> old_parked;
    std::shared_ptr<Scheduler> old_sched;
    {
        std::unique_lock lk(router_mu_);
        target = find_slot_locked(id);
        if (!target) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (target->state == ModelState::unloaded) return {RouterError::none, {}};
        if (target->state == ModelState::loading || target->state == ModelState::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        if (target->state == ModelState::parked) {
            const std::size_t pb = target->parked_bytes;
            old_parked = std::move(target->handle);
            if (old_parked) old_sched = std::move(old_parked->scheduler);
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
            parked_total_bytes_.fetch_sub(pb, std::memory_order_acq_rel);
            router_cv_.notify_all();
            lk.unlock();
            return {RouterError::none, {}};
        }
        target->state = ModelState::draining;
    }
    evict_or_park_victim(target, true);
    return {RouterError::none, {}};
}

RouterResult ModelRouter::sleep(std::string_view id) {
    if (!supports_vmm_park_) {
        return {RouterError::unsupported, "VMM RAM parking is unsupported on this platform"};
    }
    if (opts_.ram_park_budget_bytes == 0) {
        return {RouterError::unsupported,
                "RAM parking is disabled (configure --model-cache to enable)"};
    }
    std::shared_ptr<ModelSlot> target;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        target = find_slot_locked(id);
        if (!target) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (target->state == ModelState::parked) return {RouterError::none, {}};
        if (target->state != ModelState::ready) {
            return {RouterError::busy, "model is not ready"};
        }
        target->state = ModelState::draining;
    }
    wait_slot_drained(target);

    std::shared_ptr<ModelHandle> handle;
    std::shared_ptr<Scheduler> sched;
    bool aborted_for_drain = false;
    {
        std::lock_guard lk(router_mu_);
        aborted_for_drain = draining_ || closed_;
        if (aborted_for_drain) {
            if (!closed_ && target->state == ModelState::draining) {
                target->state = ModelState::ready;
            }
            router_cv_.notify_all();
        } else {
            handle = target->handle;
            sched = handle ? handle->scheduler : nullptr;
        }
    }
    if (aborted_for_drain) {
        return {RouterError::server_draining, "server is draining"};
    }
    if (!handle || !handle->engine) {
        std::lock_guard lk(router_mu_);
        if (!closed_) target->state = ModelState::unloaded;
        router_cv_.notify_all();
        return {RouterError::unsupported, "engine missing"};
    }
    const std::size_t vram_bytes = handle->engine->resident_vram_bytes();
    const std::size_t cur_parked = parked_total_bytes_.load(std::memory_order_acquire);
    const std::size_t avail = current_mem_avail_bytes();
    if (vram_bytes > 0 &&
        (cur_parked + vram_bytes > opts_.ram_park_budget_bytes ||
         avail < opts_.ram_floor_bytes + vram_bytes)) {
        {
            std::lock_guard lk(router_mu_);
            if (!draining_ && !closed_ && target->state == ModelState::draining) {
                target->state = ModelState::ready;
            }
            router_cv_.notify_all();
        }
        return {RouterError::busy, "RAM park budget or host RAM floor exceeded"};
    }

    if (sched) sched->close();
    if (!handle->engine->sleep_to_ram(opts_.ram_floor_bytes)) {
        auto new_sched = std::make_shared<Scheduler>(
            *handle->engine, handle->fmt.stop_ids(), max_queue_.load(std::memory_order_acquire));
        std::shared_ptr<Scheduler> old_sched;
        std::shared_ptr<Scheduler> rejected_sched;
        std::shared_ptr<ModelHandle> evicted_handle;
        bool was_draining = false;
        {
            std::lock_guard lk(router_mu_);
            if (draining_ || closed_) {
                was_draining = true;
                rejected_sched = std::move(new_sched);
                for (int dev : target->spec.device_indices) {
                    if (const auto it = card_owner_.find(dev);
                        it != card_owner_.end() && it->second == target->id) {
                        card_owner_.erase(it);
                    }
                }
                evicted_handle = std::move(target->handle);
                if (evicted_handle) old_sched = std::move(evicted_handle->scheduler);
                target->state = ModelState::unloaded;
            } else {
                old_sched = std::exchange(handle->scheduler, std::move(new_sched));
                target->state = ModelState::ready;
            }
            router_cv_.notify_all();
        }
        if (rejected_sched) rejected_sched->close();
        rejected_sched.reset();
        old_sched.reset();
        evicted_handle.reset();
        handle.reset();
        if (was_draining) return {RouterError::server_draining, "server is draining"};
        return {RouterError::unsupported, "model runtime does not support RAM parking"};
    }
    std::shared_ptr<Scheduler> old_sched;
    std::shared_ptr<ModelHandle> evicted_handle;
    {
        std::unique_lock lk(router_mu_);
        old_sched = std::move(handle->scheduler);
        for (int dev : target->spec.device_indices) {
            if (const auto it = card_owner_.find(dev);
                it != card_owner_.end() && it->second == target->id) {
                card_owner_.erase(it);
            }
        }
        if (draining_ || closed_) {
            evicted_handle = std::move(target->handle);
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
            router_cv_.notify_all();
            lk.unlock();
            old_sched.reset();
            evicted_handle.reset();
            handle.reset();
            return {RouterError::server_draining, "server is draining"};
        }
        target->parked_bytes = vram_bytes;
        parked_total_bytes_.fetch_add(vram_bytes, std::memory_order_acq_rel);
        target->state = ModelState::parked;
    }
    old_sched.reset();
    router_cv_.notify_all();
    return {RouterError::none, {}};
}

RouterResult ModelRouter::wake(std::string_view id) { return load(id); }

RouterResult ModelRouter::for_each_ready_engine(std::string_view id,
                                                const std::function<void(Engine&)>& fn) {
    const bool explicit_target = !id.empty();
    std::vector<std::shared_ptr<ModelSlot>> targets;
    {
        std::lock_guard lk(router_mu_);
        if (!explicit_target) {
            targets = catalog_;
        } else {
            auto s = find_slot_locked(id);
            if (!s) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
            targets.push_back(std::move(s));
        }
    }
    for (const auto& s : targets) {
        std::shared_ptr<ModelHandle> handle;
        {
            std::lock_guard lk(router_mu_);
            if (s->state != ModelState::ready || !s->handle) {
                if (explicit_target) {
                    return {RouterError::busy,
                            "model '" + s->id + "' is not ready (state=" +
                                std::string(name_of(s->state)) + ")"};
                }
                continue;
            }
            s->state = ModelState::draining;
            handle = s->handle;
        }
        struct Restore {
            ModelRouter& self;
            const std::shared_ptr<ModelSlot>& slot;
            ~Restore() noexcept {
                {
                    std::lock_guard lk(self.router_mu_);
                    if (slot->state == ModelState::draining && !self.closed_) slot->state = ModelState::ready;
                }
                self.router_cv_.notify_all();
            }
        } guard{*this, s};
        wait_slot_drained(s);
        if (handle && handle->engine) fn(*handle->engine);
    }
    return {RouterError::none, {}};
}

RouterResult ModelRouter::clear_caches(std::string_view id, tier::TierMask mask) {
    return for_each_ready_engine(id, [mask](Engine& eng) { eng.clear_caches(mask); });
}

RouterResult ModelRouter::force_park_caches(std::string_view id, std::size_t* parked_out) {
    std::size_t total = 0;
    const RouterResult r =
        for_each_ready_engine(id, [&](Engine& eng) { total += eng.flush_kv_to_disk(); });
    if (parked_out != nullptr) *parked_out = total;
    return r;
}

std::vector<LoraAdapterSpec> ModelRouter::configured_loras(std::string_view id) const {
    std::lock_guard lk(router_mu_);
    const auto s = find_slot_locked(id);
    if (!s) return {};
    return s->spec.engine_options.loras;
}

RouterResult ModelRouter::mutate_loras(
    std::string_view id,
    const std::function<RouterResult(std::vector<LoraAdapterSpec>&)>& mutator) {
    std::shared_ptr<ModelSlot> slot;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        slot = find_slot_locked(id);
    }
    if (!slot) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
    std::lock_guard lora_lk(slot->lora_mu);
    std::vector<LoraAdapterSpec> loras;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        loras = slot->spec.engine_options.loras;
    }
    const RouterResult mut_res = mutator(loras);
    if (!mut_res.ok()) return mut_res;
    return reload_with_loras_serialized(slot, std::move(loras));
}

RouterResult ModelRouter::reload_with_loras(std::string_view id,
                                            std::vector<LoraAdapterSpec> loras) {
    std::shared_ptr<ModelSlot> slot;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        slot = find_slot_locked(id);
    }
    if (!slot) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
    std::lock_guard lora_lk(slot->lora_mu);
    return reload_with_loras_serialized(slot, std::move(loras));
}

RouterResult ModelRouter::reload_with_loras_serialized(const std::shared_ptr<ModelSlot>& slot,
                                                       std::vector<LoraAdapterSpec> loras) {
    std::shared_ptr<ModelHandle> old_handle;
    std::shared_ptr<Scheduler> old_sched;
    ModelSpec prev_spec{};
    ModelSpec next_spec{};
    bool was_ready = false;
    {
        std::unique_lock lk(router_mu_);
        if (draining_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        if (slot->state == ModelState::loading || slot->state == ModelState::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        if (slot->state != ModelState::ready) {
            if (slot->state == ModelState::parked) {
                const std::size_t pb = slot->parked_bytes;
                old_handle = std::move(slot->handle);
                if (old_handle) old_sched = std::move(old_handle->scheduler);
                slot->parked_bytes = 0;
                slot->state = ModelState::unloaded;
                parked_total_bytes_.fetch_sub(pb, std::memory_order_acq_rel);
                router_cv_.notify_all();
            }
            slot->spec.engine_options.loras = std::move(loras);
            lk.unlock();
            if (old_sched) old_sched->close();
            old_sched.reset();
            old_handle.reset();
            return {RouterError::none, {}};
        }
        if (!factory_) {
            return {RouterError::unsupported, "model factory not configured for LoRA reload"};
        }
        was_ready = true;
        prev_spec = slot->spec;
        next_spec = slot->spec;
        next_spec.engine_options.loras = loras;
        slot->state = ModelState::draining;
    }
    if (!was_ready) return {RouterError::none, {}};

    wait_slot_drained(slot);
    bool aborted_for_drain = false;
    {
        std::lock_guard lk(router_mu_);
        aborted_for_drain = draining_ || closed_;
        old_handle = std::move(slot->handle);
        if (old_handle) old_sched = std::move(old_handle->scheduler);
        if (aborted_for_drain) {
            for (int dev : slot->spec.device_indices) {
                if (const auto it = card_owner_.find(dev);
                    it != card_owner_.end() && it->second == slot->id) {
                    card_owner_.erase(it);
                }
            }
            slot->state = ModelState::unloaded;
            router_cv_.notify_all();
        } else {
            slot->state = ModelState::loading;
        }
    }
    if (old_sched) old_sched->close();
    old_sched.reset();
    old_handle.reset();
    if (aborted_for_drain) {
        return {RouterError::server_draining, "server is draining"};
    }

    auto open_for = [&](const ModelSpec& sp) -> std::shared_ptr<ModelHandle> {
        LoadedModel loaded = factory_(sp);
        if (!loaded.engine) throw std::runtime_error("model factory returned null engine");
        apply_max_batch_override(*loaded.engine);
        return std::make_shared<ModelHandle>(
            slot->id, sp.device_indices, sp.max_model_len, slot->created, sp.sampling_defaults,
            std::move(loaded.engine), std::move(loaded.fmt),
            max_queue_.load(std::memory_order_acquire));
    };

    auto destroy_outside_lock = [](std::shared_ptr<ModelHandle>& h) noexcept {
        if (!h) return;
        std::shared_ptr<Scheduler> sc = std::move(h->scheduler);
        if (sc) sc->close();
        sc.reset();
        h.reset();
    };

    std::string err;
    std::shared_ptr<ModelHandle> committed;
    try {
        committed = open_for(next_spec);
    } catch (const std::exception& e) {
        err = e.what();
    } catch (...) {
        err = "unknown error reloading model with LoRA";
    }

    if (committed) {
        std::shared_ptr<ModelHandle> rejected;
        {
            std::lock_guard lk(router_mu_);
            if (draining_ || closed_) {
                rejected = std::move(committed);
                for (int dev : slot->spec.device_indices) {
                    if (const auto it = card_owner_.find(dev);
                        it != card_owner_.end() && it->second == slot->id) {
                        card_owner_.erase(it);
                    }
                }
                slot->handle.reset();
                slot->state = ModelState::unloaded;
            } else {
                if (committed->engine) apply_max_batch_override(*committed->engine);
                slot->spec.engine_options.loras = std::move(loras);
                slot->handle = std::move(committed);
                slot->state = ModelState::ready;
                slot->last_error.clear();
            }
            router_cv_.notify_all();
        }
        if (rejected) {
            destroy_outside_lock(rejected);
            return {RouterError::server_draining, "server is draining"};
        }
        return {RouterError::none, {}};
    }

    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closed_) {
            for (int dev : slot->spec.device_indices) {
                if (const auto it = card_owner_.find(dev);
                    it != card_owner_.end() && it->second == slot->id) {
                    card_owner_.erase(it);
                }
            }
            slot->handle.reset();
            slot->state = ModelState::unloaded;
            slot->last_error = err;
            ++slot->error_epoch;
            router_cv_.notify_all();
            return {RouterError::server_draining, "server is draining"};
        }
    }

    std::shared_ptr<ModelHandle> restored;
    try {
        restored = open_for(prev_spec);
    } catch (...) {
        restored.reset();
    }
    std::shared_ptr<ModelHandle> rejected_restored;
    bool drain_rejected = false;
    {
        std::lock_guard lk(router_mu_);
        if (restored && !draining_ && !closed_) {
            if (restored->engine) apply_max_batch_override(*restored->engine);
            slot->handle = std::move(restored);
            slot->state = ModelState::ready;
        } else {
            if (restored) {
                rejected_restored = std::move(restored);
                drain_rejected = true;
            }
            for (int dev : slot->spec.device_indices) {
                if (const auto it = card_owner_.find(dev);
                    it != card_owner_.end() && it->second == slot->id) {
                    card_owner_.erase(it);
                }
            }
            slot->handle.reset();
            slot->state = ModelState::unloaded;
            slot->last_error = err;
            ++slot->error_epoch;
        }
        router_cv_.notify_all();
    }
    if (rejected_restored) destroy_outside_lock(rejected_restored);
    if (drain_rejected) return {RouterError::server_draining, "server is draining"};
    return {RouterError::load_failed, err};
}

bool ModelRouter::cancel_request(std::string_view id, CancelReason reason) {
    if (id.empty()) return false;
    std::vector<BoundHandle> handles;
    {
        std::lock_guard lk(router_mu_);
        handles = snapshot_bound_handles_locked(catalog_);
    }
    for (const auto& entry : handles) {
        if (entry.scheduler && entry.scheduler->cancel_by_id(id, reason)) return true;
    }
    return false;
}

std::vector<JobSnapshot> ModelRouter::in_flight_requests() const {
    std::vector<BoundHandle> handles;
    {
        std::lock_guard lk(router_mu_);
        handles = snapshot_bound_handles_locked(catalog_);
    }
    std::vector<JobSnapshot> out;
    for (const auto& entry : handles) {
        if (!entry.scheduler) continue;
        std::vector<JobSnapshot> sub = entry.scheduler->in_flight();
        for (JobSnapshot& js : sub) {
            if (js.model_id.empty()) js.model_id = entry.handle->model_id;
            out.push_back(std::move(js));
        }
    }
    return out;
}

void ModelRouter::set_max_queue(int max_queue) noexcept {
    const int clamped = std::max(0, max_queue);
    max_queue_.store(clamped, std::memory_order_release);
    std::vector<BoundHandle> handles;
    {
        std::lock_guard lk(router_mu_);
        handles = snapshot_bound_handles_locked(catalog_);
    }
    for (const auto& entry : handles) {
        if (entry.scheduler) entry.scheduler->set_max_queue(clamped);
    }
}

int ModelRouter::active_max_batch() const noexcept {
    std::lock_guard lk(router_mu_);
    int limit = 1;
    bool any_ready = false;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready && s->handle && s->handle->engine) {
            const int cap = std::max(1, s->handle->engine->max_batch());
            limit = any_ready ? std::min(limit, cap) : cap;
            any_ready = true;
        }
    }
    return limit;
}

int ModelRouter::effective_max_batch() const noexcept {  // dead-wiring-ok: test-hook
    const int cap = active_max_batch();
    const int ov = max_batch_override_.load(std::memory_order_acquire);
    return ov > 0 ? std::min(cap, ov) : cap;
}

bool ModelRouter::set_max_batch_limit(int max_batch) noexcept {
    if (max_batch < 1) return false;
    std::lock_guard lk(router_mu_);
    std::vector<std::shared_ptr<ModelHandle>> handles;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready && s->handle && s->handle->engine) {
            if (max_batch > std::max(1, s->handle->engine->max_batch())) return false;
            handles.push_back(s->handle);
        }
    }
    if (handles.empty() && max_batch != 1) return false;
    for (const auto& h : handles) {
        const int clamped = std::min(max_batch, std::max(1, h->engine->max_batch()));
        if (!h->engine->set_max_batch_limit(clamped)) return false;
    }
    max_batch_override_.store(max_batch, std::memory_order_release);
    return true;
}

int ModelRouter::ready_count() const noexcept {
    std::lock_guard lk(router_mu_);
    int count = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready &&
            (!s->handle || !s->handle->engine || s->handle->engine->is_healthy())) {
            ++count;
        }
    }
    return count;
}

bool ModelRouter::has_unhealthy_model() const noexcept {
    std::lock_guard lk(router_mu_);
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready && s->handle && s->handle->engine &&
            !s->handle->engine->is_healthy()) {
            return true;
        }
    }
    return false;
}

bool ModelRouter::all_models_failed() const noexcept {
    std::lock_guard lk(router_mu_);
    if (catalog_.empty()) return false;
    for (const auto& s : catalog_) {
        if (s->state != ModelState::unloaded || s->error_epoch == 0 || s->last_error.empty()) {
            return false;
        }
    }
    return true;
}

void ModelRouter::begin_drain() noexcept {
    {
        std::lock_guard lk(router_mu_);
        draining_ = true;
    }
    router_cv_.notify_all();
}

void ModelRouter::close() noexcept {
    std::thread to_join;
    bool is_closer = false;
    {
        std::lock_guard wlk(watchdog_mu_);
        if (!stop_watchdog_) {
            stop_watchdog_ = true;
            is_closer = true;
            to_join = std::move(watchdog_thread_);
        }
    }
    if (!is_closer) {
        std::unique_lock lk(router_mu_);
        router_cv_.wait(lk, [&] { return closed_; });
        return;
    }
    watchdog_cv_.notify_all();
    if (to_join.joinable()) to_join.join();

    std::vector<BoundHandle> handles;
    {
        std::lock_guard lk(router_mu_);
        draining_ = true;
        for (const auto& s : catalog_) {
            if (s->handle) {
                auto h = std::move(s->handle);
                auto sc = std::move(h->scheduler);
                handles.push_back(BoundHandle{std::move(h), std::move(sc)});
            }
            s->parked_bytes = 0;
            s->state = ModelState::unloaded;
        }
        card_owner_.clear();
        parked_total_bytes_.store(0, std::memory_order_release);
    }
    router_cv_.notify_all();
    for (auto& entry : handles) {
        if (entry.scheduler) {
            entry.scheduler->close();
            entry.scheduler.reset();
        }
        if (entry.handle && entry.handle->engine) {
            try { (void)entry.handle->engine->flush_kv_to_disk(); } catch (...) {}
        }
    }
    handles.clear();
    {
        std::lock_guard lk(router_mu_);
        closed_ = true;
    }
    router_cv_.notify_all();
}

std::size_t ModelRouter::current_mem_avail_bytes() const noexcept {
    if (opts_.mem_avail_fn) {
        try { return opts_.mem_avail_fn(); } catch (...) { return 0; }
    }
    return os::host_mem_info().effective_available_bytes();
}

void ModelRouter::watchdog_loop() {
    try {
        std::unique_lock wlk(watchdog_mu_);
        const auto interval = std::chrono::milliseconds(std::max(5, opts_.park_monitor_interval_ms));
        while (!stop_watchdog_) {
            watchdog_cv_.wait_for(wlk, interval, [&] { return stop_watchdog_; });
            if (stop_watchdog_) break;
            wlk.unlock();

            if (parked_total_bytes_.load(std::memory_order_acquire) > 0 &&
                current_mem_avail_bytes() < opts_.ram_floor_bytes) {
                std::shared_ptr<ModelHandle> evicted_handle;
                std::shared_ptr<Scheduler> evicted_sched;
                {
                    std::lock_guard lk(router_mu_);
                    std::shared_ptr<ModelSlot> oldest;
                    for (const auto& s : catalog_) {
                        if (s->state != ModelState::parked) continue;
                        if (!oldest || s->last_used_tick < oldest->last_used_tick) oldest = s;
                    }
                    if (oldest) {
                        const std::size_t pb = oldest->parked_bytes;
                        evicted_handle = std::move(oldest->handle);
                        if (evicted_handle) evicted_sched = std::move(evicted_handle->scheduler);
                        oldest->parked_bytes = 0;
                        oldest->state = ModelState::unloaded;
                        parked_total_bytes_.fetch_sub(pb, std::memory_order_acq_rel);
                        router_cv_.notify_all();
                    }
                }
                evicted_sched.reset();
                evicted_handle.reset();
            }

            wlk.lock();
        }
    } catch (const std::exception& e) {
        log::error(std::string("ModelRouter watchdog error: ") + e.what());
    } catch (...) {
        log::error("ModelRouter watchdog error: unknown exception");
    }
}

}  // namespace seppia::serve

#include "serve/router.h"

#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/scope.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <ctime>
#include <exception>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace seppia::serve {

struct ModelSlot {
    std::string id;
    ModelSpec spec;
    ModelPhase state = ModelPhase::unloaded;
    uint64_t last_used_tick = 0;
    std::size_t parked_bytes = 0;
    int64_t created = 0;
    std::string last_error;
    uint64_t error_epoch = 0;
    std::shared_ptr<ModelHandle> handle;
    std::weak_ptr<std::condition_variable> router_cv;

    // Lock-order race/deadlock fence: stop_mu -> drain_mu -> slot->lora_mu -> router_mu_ -> slot->mu -> loop_mu_ -> kv_pool_mu_ -> tier_mu_.
    mutable std::mutex lora_mu;
    mutable std::mutex mu;
    std::condition_variable drain_cv;
    int busy = 0;
    int read_refs = 0;
};

namespace {

std::vector<std::string> dynamic_lora_names(const ModelSpec& spec) {
    std::vector<std::string> names;
    if (spec.engine_options.lora_mode != LoraMode::dynamic) return names;
    for (const LoraAdapterSpec& lora : spec.engine_options.loras) names.push_back(lora.id);
    return names;
}

std::optional<int32_t> lora_index(const ModelSpec& spec, std::string_view name) {
    if (spec.engine_options.lora_mode != LoraMode::dynamic) return std::nullopt;
    const auto& loras = spec.engine_options.loras;
    const auto it = std::ranges::find(loras, name, &LoraAdapterSpec::id);
    if (it == loras.end()) return std::nullopt;
    return static_cast<int32_t>(it - loras.begin());
}

uint64_t hash_bytes(uint64_t h, std::string_view s) noexcept {
    h = math::hash_combine(h, static_cast<uint64_t>(s.size()));
    for (unsigned char c : s) {
        h = (h ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
    }
    return math::splitmix64(h);
}

void hash_model_spec(const ModelSpec& spec, const Engine& engine, uint64_t& model_hash_out,
                     uint64_t& edit_hash_out) noexcept {
    uint64_t mh = 0x5E991A004D4F444CULL;
    mh = hash_bytes(mh, spec.id);
    try {
        mh = hash_bytes(mh, os::path_utf8(spec.engine_options.model_path));
        if (spec.engine_options.lora_mode != LoraMode::dynamic) {
            for (const LoraAdapterSpec& l : spec.engine_options.loras) {
                mh = hash_bytes(mh, l.id);
                mh = hash_bytes(mh, os::path_utf8(l.path));
                mh = math::hash_combine(mh,
                                        static_cast<uint64_t>(std::bit_cast<uint32_t>(l.strength)));
            }
        }
    } catch (...) {
    }

    uint64_t eh = 0;
    bool has_edit = false;
    const weights::edit::Settings& es = spec.engine_options.edit;
    try {
        if (es.ablation_path.has_value() && !es.ablation_path->empty()) {
            has_edit = true;
            eh = hash_bytes(eh ^ 0xA81A710BULL, os::path_utf8(*es.ablation_path));
        }
        if (es.steer_path.has_value() && !es.steer_path->empty()) {
            has_edit = true;
            eh = hash_bytes(eh ^ 0x57EE4001ULL, os::path_utf8(*es.steer_path));
            eh = math::hash_combine(eh,
                                    static_cast<uint64_t>(std::bit_cast<uint32_t>(es.steer_scale)));
        }
        if (!es.control_vectors.empty()) {
            has_edit = true;
            for (const weights::edit::ControlVector& cv : es.control_vectors) {
                eh = hash_bytes(eh ^ 0xC7EC7002ULL, os::path_utf8(cv.path));
                eh = math::hash_combine(eh,
                                        static_cast<uint64_t>(std::bit_cast<uint32_t>(cv.scale)));
            }
            eh = math::hash_combine(
                eh, static_cast<uint64_t>(static_cast<uint32_t>(es.control_layer_start)));
            eh = math::hash_combine(
                eh, static_cast<uint64_t>(static_cast<uint32_t>(es.control_layer_end)));
        }
    } catch (...) {
    }

    try {
        const LiveStats st = engine.live_stats();
        for (const LoraAdapterInfo& l : st.active_loras) {
            if (l.mode == LoraMode::dynamic) continue;
            mh = hash_bytes(mh ^ 0x104A104AULL, l.id);
            mh = hash_bytes(mh, l.path_utf8);
            mh = math::hash_combine(mh, static_cast<uint64_t>(std::bit_cast<uint32_t>(l.strength)));
            mh = math::hash_combine(mh, static_cast<uint64_t>(l.mode));
        }
        if (st.edit_kind != weights::edit::Kind::none) {
            has_edit = true;
            eh = math::hash_combine(eh ^ 0xED17ED17ULL, static_cast<uint64_t>(st.edit_kind));
        }
    } catch (...) {
    }

    model_hash_out = mh != 0 ? mh : 1ULL;
    edit_hash_out = has_edit ? (eh != 0 ? eh : 1ULL) : 0ULL;
}

void erase_card_owners_locked(std::unordered_map<int, std::string>& card_owner,
                              const ModelSlot& slot) noexcept {
    for (int dev : slot.spec.device_indices) {
        if (const auto it = card_owner.find(dev); it != card_owner.end() && it->second == slot.id) {
            card_owner.erase(it);
        }
    }
}

void close_handle_outside_lock(std::shared_ptr<ModelHandle>& handle) noexcept {
    if (!handle) return;
    std::shared_ptr<engine::Scheduler> sc = handle->scheduler;
    if (sc) {
        try {
            sc->close();
        } catch (...) {
        }
    }
    sc.reset();
    handle.reset();
}

}  // namespace

SlotPin::SlotPin(std::shared_ptr<ModelSlot> slot, std::shared_ptr<ModelHandle> handle,
                 std::shared_ptr<engine::Scheduler> scheduler) noexcept
    : slot_(std::move(slot)), handle_(std::move(handle)), scheduler_(std::move(scheduler)) {}

SlotPin::~SlotPin() noexcept { release(); }

SlotPin::SlotPin(SlotPin&& other) noexcept
    : slot_(std::move(other.slot_)),
      handle_(std::move(other.handle_)),
      scheduler_(std::move(other.scheduler_)) {}

SlotPin& SlotPin::operator=(SlotPin&& other) noexcept {
    if (this != &other) {
        release();
        slot_ = std::move(other.slot_);
        handle_ = std::move(other.handle_);
        scheduler_ = std::move(other.scheduler_);
    }
    return *this;
}

SlotPin SlotPin::pin_locked(const std::shared_ptr<ModelSlot>& slot, bool ready_only,
                            bool router_closing) noexcept {
    if (router_closing || !slot || !slot->handle) return {};
    if (ready_only && slot->state != ModelPhase::ready) return {};
    if (!ready_only && slot->state != ModelPhase::ready && slot->state != ModelPhase::draining) {
        return {};
    }
    std::shared_ptr<ModelHandle> h = slot->handle;
    std::shared_ptr<engine::Scheduler> sc = h ? h->scheduler : nullptr;
    {
        std::lock_guard slk(slot->mu);
        ++slot->read_refs;
    }
    return SlotPin(slot, std::move(h), std::move(sc));
}

void SlotPin::release() noexcept {
    if (!slot_) return;
    scheduler_.reset();
    handle_.reset();
    bool notify_drain = false;
    bool notify_router = false;
    {
        // Acquire slot->mu only (never router_mu_) to preserve lock hierarchy in ~SlotPin.
        std::lock_guard lk(slot_->mu);
        if (slot_->read_refs > 0) --slot_->read_refs;
        notify_drain = (slot_->read_refs == 0);
        notify_router = (slot_->busy == 0 && slot_->read_refs == 0);
    }
    if (notify_drain) slot_->drain_cv.notify_all();
    if (notify_router) {
        if (auto cv = slot_->router_cv.lock()) cv->notify_all();
    }
    slot_.reset();
}

ModelHandle::ModelHandle(std::string model_id_in, std::vector<int> devices_in, int max_len_in,
                         int64_t created_in, Sampling sampling_in,
                         std::unique_ptr<Engine> engine_in, text::ChatFormat fmt_in, int max_queue,
                         uint64_t model_hash_in, uint64_t edit_hash_in)
    : model_id(std::move(model_id_in)),
      device_indices(std::move(devices_in)),
      max_model_len(max_len_in > 0 ? std::min(max_len_in, engine_in->max_ctx_tokens())
                                   : engine_in->max_ctx_tokens()),
      created(created_in),
      sampling_defaults(std::move(sampling_in)),
      model_hash(model_hash_in),
      edit_hash(edit_hash_in),
      engine(std::move(engine_in)),
      fmt(std::move(fmt_in)),
      grammar(fmt),
      scheduler(std::make_shared<engine::Scheduler>(*engine, fmt.stop_ids(), max_queue)) {}

ModelHandle::~ModelHandle() {
    if (scheduler) scheduler->close();
}

ModelPin::ModelPin(std::shared_ptr<ModelSlot> slot, std::shared_ptr<ModelHandle> handle) noexcept
    : slot_(std::move(slot)), handle_(std::move(handle)) {}

ModelPin::~ModelPin() noexcept { release(); }

ModelPin::ModelPin(ModelPin&& other) noexcept
    : slot_(std::move(other.slot_)), handle_(std::move(other.handle_)) {}

ModelPin& ModelPin::operator=(ModelPin&& other) noexcept {
    if (this != &other) {
        release();
        slot_ = std::move(other.slot_);
        handle_ = std::move(other.handle_);
    }
    return *this;
}

std::optional<int32_t> ModelPin::lora_of(std::string_view served_name) const {
    if (served_name == slot_->id) return k_no_lora;
    return lora_index(slot_->spec, served_name);
}

void ModelPin::release() noexcept {
    if (!slot_) return;
    handle_.reset();
    bool notify = false;
    {
        // Level 2 lock only: never acquire router_mu_ inside ~ModelPin to prevent inversion.
        std::lock_guard lk(slot_->mu);
        if (slot_->busy > 0) --slot_->busy;
        notify = (slot_->busy == 0 && slot_->read_refs == 0);
    }
    if (notify) {
        slot_->drain_cv.notify_all();
        if (auto cv = slot_->router_cv.lock()) cv->notify_all();
    }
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
    if (!(opts.queue_timeout_s > 0.0) || !std::isfinite(opts.queue_timeout_s) ||
        opts.queue_timeout_s > k_max_router_timeout_s) {
        throw std::invalid_argument("--queue-timeout-s must be in (0, 86400]");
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
    for (const ModelSpec& spec : specs) {
        for (const std::string& name : dynamic_lora_names(spec)) {
            if (!seen_ids.insert(name).second) {
                throw std::invalid_argument("model name is already served: '" + name +
                                            "' (--lora applies to every model; set lora per section "
                                            "in --models-preset)");
            }
        }
    }
}

struct ModelRouter::PendingSwapScope {
    ModelRouter& router;
    std::string id;
    bool active = false;

    PendingSwapScope(ModelRouter& r, std::string model_id) : router(r), id(std::move(model_id)) {}

    void register_locked() {
        if (!active) {
            ++router.pending_swaps_[id];
            active = true;
        }
    }

    ~PendingSwapScope() noexcept {
        if (!active) return;
        {
            std::lock_guard lk(router.router_mu_);
            if (const auto it = router.pending_swaps_.find(id); it != router.pending_swaps_.end()) {
                if (--it->second <= 0) router.pending_swaps_.erase(it);
            }
        }
        router.router_cv_->notify_all();
    }
};

struct ModelRouter::OpScope {
    ModelRouter& router;
    bool active = false;

    explicit OpScope(ModelRouter& r, bool allow_during_drain = false) noexcept : router(r) {
        std::lock_guard lk(router.router_mu_);
        if (router.closing_ || router.closed_ || (!allow_during_drain && router.draining_)) return;
        ++router.in_flight_ops_;
        active = true;
    }

    ~OpScope() noexcept {
        if (!active) return;
        std::lock_guard lk(router.router_mu_);
        if (router.in_flight_ops_ > 0) --router.in_flight_ops_;
        if (router.in_flight_ops_ == 0) router.ops_cv_.notify_all();
    }

    OpScope(const OpScope&) = delete;
    OpScope& operator=(const OpScope&) = delete;

    explicit operator bool() const noexcept { return active; }
};

ModelRouter::ModelRouter(std::vector<ModelSpec> specs, RouterOptions options,
                         ModelLoaderFn load_model)
    : opts_(std::move(options)),
      load_model_(std::move(load_model)),
      supports_vmm_park_(os::supports_vmm_ram_parking()),
      router_cv_(std::make_shared<std::condition_variable>()),
      max_queue_(std::max(0, opts_.max_queue_per_model)) {
    validate_router_options(specs, opts_, supports_vmm_park_);
    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    catalog_.reserve(specs.size());
    for (ModelSpec& spec : specs) {
        auto slot = std::make_shared<ModelSlot>();
        slot->id = spec.id;
        slot->spec = std::move(spec);
        slot->created = now;
        slot->router_cv = router_cv_;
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
    (void)engine.set_max_batch_limit(std::min(override_limit, std::max(1, engine.max_batch())));
}

void ModelRouter::free_parked_bytes_locked(std::size_t bytes) noexcept {
    if (bytes == 0) return;
    unreserve_ram_park_locked(bytes);
    const std::size_t cur = parked_total_bytes_.load(std::memory_order_acquire);
    parked_total_bytes_.fetch_sub(std::min(cur, bytes), std::memory_order_acq_rel);
}

void ModelRouter::reset_unloaded_locked(ModelSlot& slot, std::size_t free_reserved_bytes) noexcept {
    unreserve_ram_park_locked(free_reserved_bytes);
    erase_card_owners_locked(card_owner_, slot);
    slot.handle.reset();
    slot.parked_bytes = 0;
    slot.state = ModelPhase::unloaded;
}

void ModelRouter::complete_unload(const std::shared_ptr<ModelSlot>& slot,
                                  std::shared_ptr<ModelHandle>& handle,
                                  std::size_t reserved_bytes) noexcept {
    close_handle_outside_lock(handle);
    {
        std::lock_guard lk(router_mu_);
        reset_unloaded_locked(*slot, reserved_bytes);
    }
    router_cv_->notify_all();
}

RouterStatus ModelRouter::drain_and_detach_slot(const std::shared_ptr<ModelSlot>& slot,
                                                DrainMode mode, CancelToken cancel,
                                                std::optional<double> timeout_s,
                                                std::shared_ptr<ModelHandle>& handle_out,
                                                bool restore_ready_on_fail) {
    const bool abort_on_drain = (mode != DrainMode::unload);
    auto restore_ready_locked = [&] {
        if (restore_ready_on_fail && !closing_ && !closed_ &&
            slot->state == ModelPhase::draining && slot->handle) {
            slot->state = ModelPhase::ready;
        }
    };
    for (;;) {
        const RouterStatus dr = wait_slot_drained(slot, cancel, timeout_s);
        if (!dr.ok()) {
            if (restore_ready_on_fail) {
                {
                    std::lock_guard lk(router_mu_);
                    restore_ready_locked();
                }
                router_cv_->notify_all();
            }
            return dr;
        }
        std::lock_guard lk(router_mu_);
        if (abort_on_drain && (draining_ || closing_ || closed_)) {
            if (restore_ready_on_fail) {
                restore_ready_locked();
                router_cv_->notify_all();
            }
            return {RouterError::server_draining, "server is draining"};
        }
        std::lock_guard slk(slot->mu);
        if (slot->busy == 0 && slot->read_refs == 0) {
            handle_out = std::move(slot->handle);
            if (mode == DrainMode::reload) slot->state = ModelPhase::loading;
            return {RouterError::none, {}};
        }
    }
}

std::shared_ptr<ModelHandle> ModelRouter::make_handle(const ModelSpec& spec, int64_t created,
                                                      std::unique_ptr<Engine> engine,
                                                      text::ChatFormat fmt) const {
    apply_max_batch_override(*engine);
    uint64_t mh = 0;
    uint64_t eh = 0;
    hash_model_spec(spec, *engine, mh, eh);
    return std::make_shared<ModelHandle>(
        spec.id, spec.device_indices, spec.max_model_len, created, spec.sampling_defaults,
        std::move(engine), std::move(fmt), max_queue_.load(std::memory_order_acquire), mh, eh);
}

std::shared_ptr<ModelHandle> ModelRouter::open_spec_handle(const ModelSpec& spec,
                                                           int64_t created) const {
    if (!load_model_) {
        throw std::runtime_error("no model loader configured for '" + spec.id + "'");
    }
    LoadedModel loaded = load_model_(spec);
    if (!loaded.engine) {
        throw std::runtime_error("model loader returned null engine for '" + spec.id + "'");
    }
    return make_handle(spec, created, std::move(loaded.engine), std::move(loaded.fmt));
}

RouterStatus ModelRouter::open_and_commit_slot(
    const std::shared_ptr<ModelSlot>& slot, const ModelSpec& spec,
    std::optional<std::vector<LoraAdapterSpec>> commit_loras, bool pin_busy, ModelPin* out_pin) {
    std::shared_ptr<ModelHandle> committed;
    try {
        committed = open_spec_handle(spec, slot->created);
    } catch (const std::exception& e) {
        return {RouterError::load_failed, e.what()};
    } catch (...) {
        return {RouterError::load_failed, "unknown error loading model"};
    }

    std::shared_ptr<ModelHandle> rejected;
    {
        std::unique_lock lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            rejected = std::move(committed);
        } else {
            if (committed->engine) apply_max_batch_override(*committed->engine);
            if (commit_loras.has_value()) {
                slot->spec.engine_options.loras = std::move(*commit_loras);
            }
            for (int dev : slot->spec.device_indices) card_owner_[dev] = slot->id;
            slot->handle = committed;
            slot->parked_bytes = 0;
            slot->state = ModelPhase::ready;
            slot->last_used_tick = ++lru_clock_;
            slot->last_error.clear();
            if (pin_busy) {
                std::lock_guard slot_lk(slot->mu);
                ++slot->busy;
            }
            router_cv_->notify_all();
            lk.unlock();
            if (pin_busy && out_pin != nullptr) *out_pin = ModelPin(slot, std::move(committed));
            return {RouterError::none, {}};
        }
    }
    complete_unload(slot, rejected);
    return {RouterError::server_draining, "server is draining"};
}

void ModelRouter::adopt_loaded(const std::string& id, std::unique_ptr<Engine> engine,
                               text::ChatFormat fmt) {
    if (!engine) throw std::invalid_argument("ModelRouter::adopt_loaded: engine is null");
    OpScope op_scope(*this);
    if (!op_scope) {
        engine.reset();
        return;
    }
    std::shared_ptr<ModelSlot> slot;
    ModelSpec spec_copy{};
    int64_t created_copy = 0;
    std::shared_ptr<ModelHandle> old_handle;
    bool drain_ready = false;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) return;
        slot = find_slot_locked(id);
        if (!slot) throw std::invalid_argument("ModelRouter::adopt_loaded: unknown model " + id);
        if (slot->state == ModelPhase::loading || slot->state == ModelPhase::draining) {
            throw std::runtime_error("ModelRouter::adopt_loaded: model '" + id + "' is busy");
        }
        spec_copy = slot->spec;
        created_copy = slot->created;
        if (slot->state == ModelPhase::parked) {
            free_parked_bytes_locked(std::exchange(slot->parked_bytes, 0));
            old_handle = std::move(slot->handle);
            slot->state = ModelPhase::loading;
        } else if (slot->handle) {
            slot->state = ModelPhase::draining;
            drain_ready = true;
        } else {
            slot->state = ModelPhase::loading;
        }
    }
    if (drain_ready) {
        const RouterStatus dr =
            drain_and_detach_slot(slot, DrainMode::reload, CancelToken{}, std::nullopt, old_handle);
        if (!dr.ok()) {
            engine.reset();
            return;
        }
    }
    close_handle_outside_lock(old_handle);

    std::shared_ptr<ModelHandle> handle;
    try {
        handle = make_handle(spec_copy, created_copy, std::move(engine), std::move(fmt));
    } catch (...) {
        {
            std::lock_guard lk(router_mu_);
            reset_unloaded_locked(*slot);
        }
        router_cv_->notify_all();
        throw;
    }
    std::shared_ptr<ModelHandle> rejected;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            rejected = std::move(handle);
        } else {
            for (int dev : slot->spec.device_indices) card_owner_[dev] = slot->id;
            slot->handle = std::move(handle);
            slot->state = ModelPhase::ready;
            slot->last_used_tick = ++lru_clock_;
            slot->last_error.clear();
        }
    }
    if (rejected) {
        complete_unload(slot, rejected);
        return;
    }
    router_cv_->notify_all();
}

std::shared_ptr<ModelSlot> ModelRouter::find_slot_locked(std::string_view id) const noexcept {
    if (id.empty() && catalog_.size() == 1) return catalog_[0];
    const auto it = by_id_.find(id);
    return it == by_id_.end() ? nullptr : it->second;
}

std::shared_ptr<ModelSlot> ModelRouter::find_served_locked(std::string_view name) const {
    if (auto slot = find_slot_locked(name)) return slot;
    for (const auto& slot : catalog_) {
        if (lora_index(slot->spec, name)) return slot;
    }
    return nullptr;
}

bool ModelRouter::has_conflicting_pending_swap_locked(const ModelSlot& slot) const {
    if (pending_swaps_.empty()) return false;
    const bool at_capacity = active_resident_count_locked() >= opts_.max_loaded_models;
    for (const auto& [other_id, count] : pending_swaps_) {
        if (count <= 0 || other_id == slot.id) continue;
        const auto it = by_id_.find(other_id);
        if (it == by_id_.end()) continue;
        const ModelSlot& other = *it->second;
        if (other.state == ModelPhase::ready || other.state == ModelPhase::loading) continue;
        for (int dev : other.spec.device_indices) {
            if (std::find(slot.spec.device_indices.begin(), slot.spec.device_indices.end(), dev) !=
                slot.spec.device_indices.end()) {
                return true;
            }
        }
        if (at_capacity) {
            bool replaces_same_card = false;
            for (int dev : other.spec.device_indices) {
                if (const auto cit = card_owner_.find(dev);
                    cit != card_owner_.end() && cit->second != other.id) {
                    replaces_same_card = true;
                    break;
                }
            }
            if (!replaces_same_card) return true;
        }
    }
    return false;
}

int ModelRouter::active_resident_count_locked() const noexcept {
    int n = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelPhase::ready || s->state == ModelPhase::loading ||
            s->state == ModelPhase::draining) {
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
        if (sit->second->state == ModelPhase::loading ||
            sit->second->state == ModelPhase::draining) {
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
        if (sit->second->state != ModelPhase::ready || !is_idle(*sit->second)) return false;
        if (picked.insert(sit->second->id).second) victims_out.push_back(sit->second);
    }

    int projected = active_resident_count_locked() - static_cast<int>(victims_out.size());
    while (projected >= opts_.max_loaded_models) {
        std::shared_ptr<ModelSlot> oldest;
        for (const auto& s : catalog_) {
            if (s->id == target->id || s->state != ModelPhase::ready || picked.contains(s->id) ||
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

void ModelRouter::wake_all_slot_drains_locked() noexcept {
    for (const auto& s : catalog_) {
        if (!s) continue;
        {
            std::lock_guard slk(s->mu);
        }
        s->drain_cv.notify_all();
    }
}

RouterStatus ModelRouter::wait_slot_drained(const std::shared_ptr<ModelSlot>& slot,
                                            CancelToken cancel,
                                            std::optional<double> timeout_s) {
    const bool has_deadline = timeout_s.has_value();
    const auto deadline =
        has_deadline ? (Clock::now() + clamp_timeout_duration(*timeout_s)) : Clock::time_point{};
    std::unique_lock lk(slot->mu);
    for (;;) {
        if (slot->busy == 0 && slot->read_refs == 0) return {RouterError::none, {}};
        if (drain_abort_.load(std::memory_order_acquire)) {
            return {RouterError::server_draining, "server is draining"};
        }
        if (cancel.is_requested()) {
            return {RouterError::queue_timeout, "operation cancelled while draining slot"};
        }
        if (has_deadline && Clock::now() >= deadline) {
            return {RouterError::busy, "timed out waiting for active requests to drain"};
        }
        auto pred = [&] {
            return (slot->busy == 0 && slot->read_refs == 0) ||
                   drain_abort_.load(std::memory_order_acquire) || cancel.is_requested();
        };
        if (has_deadline) {
            const auto slice =
                cancel.has_source()
                    ? std::min(deadline, Clock::now() + std::chrono::milliseconds(15))
                    : deadline;
            slot->drain_cv.wait_until(lk, slice, pred);
        } else if (cancel.has_source()) {
            slot->drain_cv.wait_for(lk, std::chrono::milliseconds(15), pred);
        } else {
            slot->drain_cv.wait(lk, pred);
        }
    }
}

bool ModelRouter::try_reserve_ram_park_locked(std::size_t vram_bytes,
                                              std::size_t avail_bytes) noexcept {
    const bool fits_budget =
        vram_bytes <= opts_.ram_park_budget_bytes &&
        ram_park_reserved_bytes_ <= opts_.ram_park_budget_bytes - vram_bytes;
    const bool fits_floor =
        avail_bytes >= opts_.ram_floor_bytes && avail_bytes - opts_.ram_floor_bytes >= vram_bytes;
    if (!fits_budget || !fits_floor) return false;
    ram_park_reserved_bytes_ += vram_bytes;
    return true;
}

void ModelRouter::unreserve_ram_park_locked(std::size_t bytes) noexcept {
    ram_park_reserved_bytes_ =
        ram_park_reserved_bytes_ >= bytes ? (ram_park_reserved_bytes_ - bytes) : 0;
}

bool ModelRouter::commit_parked_slot(const std::shared_ptr<ModelSlot>& slot,
                                     std::shared_ptr<ModelHandle>& handle, std::size_t vram_bytes,
                                     std::size_t reserved) noexcept {
    bool aborted = false;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            aborted = true;
        } else {
            erase_card_owners_locked(card_owner_, *slot);
            slot->handle = std::move(handle);
            slot->parked_bytes = vram_bytes;
            parked_total_bytes_.fetch_add(vram_bytes, std::memory_order_acq_rel);
            slot->state = ModelPhase::parked;
        }
    }
    if (aborted) {
        complete_unload(slot, handle, reserved);
        return false;
    }
    router_cv_->notify_all();
    return true;
}

RouterStatus ModelRouter::evict_or_park_victim(const std::shared_ptr<ModelSlot>& victim,
                                               DrainMode mode, CancelToken cancel,
                                               std::optional<double> timeout_s,
                                               bool restore_ready_on_fail) {
    std::shared_ptr<ModelHandle> handle;
    const RouterStatus dr = drain_and_detach_slot(victim, DrainMode::unload, cancel, timeout_s,
                                                  handle, restore_ready_on_fail);
    if (!dr.ok()) return dr;
    if (!handle) {
        complete_unload(victim, handle);
        return {RouterError::none, {}};
    }

    bool parked = false;
    std::size_t vram_bytes = 0;
    std::size_t reserved = 0;
    if (mode == DrainMode::park && opts_.ram_park_budget_bytes > 0 && supports_vmm_park_) {
        try {
            vram_bytes = handle->engine ? handle->engine->resident_vram_bytes() : 0;
            if (vram_bytes > 0) {
                const std::size_t avail = mem_avail_bytes();
                bool can_reserve = false;
                {
                    std::lock_guard lk(router_mu_);
                    if (!draining_ && !closing_ && !closed_ &&
                        try_reserve_ram_park_locked(vram_bytes, avail)) {
                        reserved = vram_bytes;
                        can_reserve = true;
                    }
                }
                if (can_reserve) {
                    if (handle->scheduler) handle->scheduler->close();
                    if (handle->engine->sleep_to_ram(opts_.ram_floor_bytes)) {
                        parked = true;
                    } else {
                        std::lock_guard lk(router_mu_);
                        unreserve_ram_park_locked(std::exchange(reserved, 0));
                    }
                }
            }
        } catch (...) {
            if (reserved > 0) {
                std::lock_guard lk(router_mu_);
                unreserve_ram_park_locked(std::exchange(reserved, 0));
            }
            parked = false;
        }
    }

    if (parked) {
        return commit_parked_slot(victim, handle, vram_bytes, reserved)
                   ? RouterStatus{RouterError::none, {}}
                   : RouterStatus{RouterError::server_draining, "server is draining"};
    }
    complete_unload(victim, handle);
    return {RouterError::none, {}};
}

ModelAcquire ModelRouter::try_acquire_ready(std::string_view id) {
    std::lock_guard lk(router_mu_);
    if (draining_ || closing_ || closed_) {
        return {{}, {RouterError::server_draining, "server is draining"}};
    }
    auto target = find_served_locked(id);
    if (!target) {
        return {{}, {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"}};
    }
    if (target->state == ModelPhase::ready && target->handle &&
        !has_conflicting_pending_swap_locked(*target)) {
        target->last_used_tick = ++lru_clock_;
        std::lock_guard slot_lk(target->mu);
        ++target->busy;
        return {ModelPin(target, target->handle), {RouterError::none, {}}};
    }
    return {{}, {RouterError::busy, "model is not immediately ready"}};
}

SlotPin ModelRouter::pin_slot(std::string_view id, bool ready_only) const noexcept {
    std::lock_guard lk(router_mu_);
    return SlotPin::pin_locked(find_slot_locked(id), ready_only, closing_ || closed_);
}

ModelAcquire ModelRouter::acquire(std::string_view id, CancelToken cancel) {
    OpScope op_scope(*this);
    if (!op_scope) return {{}, {RouterError::server_draining, "server is draining"}};
    const auto deadline = Clock::now() + clamp_timeout_duration(opts_.queue_timeout_s);
    std::shared_ptr<ModelSlot> target;
    uint64_t entry_error_epoch = 0;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {{}, {RouterError::server_draining, "server is draining"}};
        }
        target = find_served_locked(id);
        if (!target) {
            return {{}, {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"}};
        }
        entry_error_epoch = target->error_epoch;
        if (target->state == ModelPhase::ready && target->handle &&
            !has_conflicting_pending_swap_locked(*target)) {
            target->last_used_tick = ++lru_clock_;
            std::lock_guard slot_lk(target->mu);
            ++target->busy;
            return {ModelPin(target, target->handle), {RouterError::none, {}}};
        }
    }

    PendingSwapScope swap_scope(*this, target->id);
    for (;;) {
        std::vector<std::shared_ptr<ModelSlot>> victims;
        bool need_load = false;
        bool was_parked = false;
        std::shared_ptr<ModelHandle> parked_handle;
        std::size_t parked_reserved_bytes = 0;

        {
            std::unique_lock lk(router_mu_);
            if (draining_ || closing_ || closed_) {
                return {{}, {RouterError::server_draining, "server is draining"}};
            }
            if (cancel.is_requested()) {
                return {{}, {RouterError::queue_timeout, "request cancelled while waiting for model"}};
            }
            if (target->state == ModelPhase::ready && target->handle) {
                if (!has_conflicting_pending_swap_locked(*target)) {
                    target->last_used_tick = ++lru_clock_;
                    std::lock_guard slot_lk(target->mu);
                    ++target->busy;
                    return {ModelPin(target, target->handle), {RouterError::none, {}}};
                }
            } else if (target->state == ModelPhase::unloaded ||
                       target->state == ModelPhase::parked) {
                swap_scope.register_locked();
                if (plan_victims_locked(target, victims)) {
                    was_parked = (target->state == ModelPhase::parked);
                    if (was_parked) {
                        parked_handle = std::move(target->handle);
                        parked_reserved_bytes = std::exchange(target->parked_bytes, 0);
                    }
                    for (const auto& v : victims) v->state = ModelPhase::draining;
                    target->state = ModelPhase::loading;
                    target->last_error.clear();
                    for (int dev : target->spec.device_indices) card_owner_[dev] = target->id;
                    need_load = true;
                }
            } else {
                swap_scope.register_locked();
            }

            if (!need_load) {
                if (Clock::now() >= deadline) {
                    return {{},
                            {RouterError::queue_timeout,
                             "timed out waiting for model '" + target->id + "'"}};
                }
                router_cv_->wait_until(
                    lk, std::min(deadline, Clock::now() + std::chrono::milliseconds(5)));
                if (draining_ || closing_ || closed_) {
                    return {{}, {RouterError::server_draining, "server is draining"}};
                }
                if (target->state == ModelPhase::unloaded && !target->last_error.empty() &&
                    target->error_epoch > entry_error_epoch) {
                    return {{}, {RouterError::load_failed, target->last_error}};
                }
                continue;
            }
        }

        bool poison_error = true;
        auto rollback = core::ScopeExit([&]() noexcept {
            close_handle_outside_lock(parked_handle);
            {
                std::lock_guard lk(router_mu_);
                free_parked_bytes_locked(std::exchange(parked_reserved_bytes, 0));
                reset_unloaded_locked(*target);
                for (const auto& v : victims) {
                    if ((v->state == ModelPhase::draining || v->state == ModelPhase::ready) &&
                        v->handle && !closing_ && !closed_) {
                        v->state = ModelPhase::ready;
                        for (int dev : v->spec.device_indices) card_owner_[dev] = v->id;
                    } else if (v->state == ModelPhase::draining) {
                        reset_unloaded_locked(*v);
                    }
                }
                if (poison_error && !draining_ && !closing_ && !closed_) {
                    target->last_error = "failed evicting victim model";
                    ++target->error_epoch;
                }
            }
            router_cv_->notify_all();
        });

        RouterStatus evict_status{RouterError::none, {}};
        for (const auto& victim : victims) {
            const auto now = Clock::now();
            const double rem_s =
                now < deadline ? std::chrono::duration<double>(deadline - now).count() : 0.0;
            evict_status = evict_or_park_victim(victim, DrainMode::park, cancel, rem_s, false);
            if (!evict_status.ok()) break;
        }
        if (!evict_status.ok()) {
            if (evict_status.error == RouterError::queue_timeout ||
                evict_status.error == RouterError::busy ||
                evict_status.error == RouterError::server_draining) {
                poison_error = false;
            }
            return {{}, evict_status};
        }

        std::shared_ptr<ModelHandle> woken;
        std::shared_ptr<engine::Scheduler> woken_sched;
        std::string load_err;
        try {
            if (was_parked && parked_handle && parked_handle->engine) {
                if (parked_handle->engine->wake_from_ram()) {
                    apply_max_batch_override(*parked_handle->engine);
                    woken_sched = std::make_shared<engine::Scheduler>(
                        *parked_handle->engine, parked_handle->fmt.stop_ids(),
                        max_queue_.load(std::memory_order_acquire));
                    woken = std::move(parked_handle);
                } else {
                    close_handle_outside_lock(parked_handle);
                }
            }
            if (parked_reserved_bytes > 0) {
                std::lock_guard lk(router_mu_);
                free_parked_bytes_locked(std::exchange(parked_reserved_bytes, 0));
            }
        } catch (const std::exception& e) {
            load_err = e.what();
        } catch (...) {
            load_err = "unknown error waking parked model";
        }

        if (woken) {
            std::shared_ptr<engine::Scheduler> old_sched;
            bool rejected = false;
            {
                std::unique_lock lk(router_mu_);
                if (!draining_ && !closing_ && !closed_) {
                    if (woken->engine) apply_max_batch_override(*woken->engine);
                    old_sched = std::exchange(woken->scheduler, std::move(woken_sched));
                    target->handle = woken;
                    target->parked_bytes = 0;
                    target->state = ModelPhase::ready;
                    target->last_used_tick = ++lru_clock_;
                    target->last_error.clear();
                    std::lock_guard slot_lk(target->mu);
                    ++target->busy;
                    rollback.dismiss();
                    router_cv_->notify_all();
                    lk.unlock();
                    old_sched.reset();
                    return {ModelPin(target, std::move(woken)), {RouterError::none, {}}};
                }
                rejected = true;
            }
            if (rejected) {
                if (woken_sched) {
                    woken_sched->close();
                    woken_sched.reset();
                }
                close_handle_outside_lock(woken);
            }
        } else if (load_err.empty()) {
            ModelPin pin;
            const RouterStatus st =
                open_and_commit_slot(target, target->spec, std::nullopt, true, &pin);
            if (st.ok()) {
                rollback.dismiss();
                return {std::move(pin), st};
            }
            if (st.error == RouterError::server_draining) {
                rollback.dismiss();
                return {{}, st};
            }
            load_err = st.detail;
        }

        if (woken_sched) {
            woken_sched->close();
            woken_sched.reset();
        }
        close_handle_outside_lock(parked_handle);
        close_handle_outside_lock(woken);

        bool was_draining = false;
        {
            std::lock_guard lk(router_mu_);
            free_parked_bytes_locked(std::exchange(parked_reserved_bytes, 0));
            reset_unloaded_locked(*target);
            was_draining = draining_ || closing_ || closed_;
            if (!load_err.empty()) {
                target->last_error = load_err;
                ++target->error_epoch;
            }
            rollback.dismiss();
        }
        router_cv_->notify_all();
        if (!load_err.empty()) return {{}, {RouterError::load_failed, load_err}};
        return {{},
                {was_draining ? RouterError::server_draining : RouterError::load_failed,
                 "server is draining"}};
    }
}

bool ModelRouter::is_ready(std::string_view id) const noexcept {
    std::lock_guard lk(router_mu_);
    const auto slot = find_slot_locked(id);
    return slot != nullptr && slot->state == ModelPhase::ready;
}

bool ModelRouter::has_model(std::string_view id) const noexcept {
    std::lock_guard lk(router_mu_);
    return find_slot_locked(id) != nullptr;
}

bool ModelRouter::serves(std::string_view name) const {
    std::lock_guard lk(router_mu_);
    return find_served_locked(name) != nullptr;
}

bool ModelRouter::has_single_name() const {
    std::lock_guard lk(router_mu_);
    return catalog_.size() == 1 && catalog_[0]->spec.engine_options.lora_mode != LoraMode::dynamic;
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
        ModelPhase phase;
        std::size_t parked_bytes;
        SlotPin slot_pin;
        std::vector<std::string> loras;
    };
    std::vector<RawSlot> raw;
    {
        std::lock_guard lock(router_mu_);
        raw.reserve(catalog_.size());
        for (const auto& s : catalog_) {
            raw.push_back(RawSlot{s, s->state, s->parked_bytes,
                                  SlotPin::pin_locked(s, true, closing_ || closed_),
                                  dynamic_lora_names(s->spec)});
        }
    }
    std::vector<ModelSnapshot> out;
    out.reserve(raw.size());
    for (const RawSlot& entry : raw) {
        const auto& handle = entry.slot_pin.handle();
        const auto& scheduler = entry.slot_pin.scheduler();
        ModelSnapshot snapshot{};
        snapshot.id = entry.slot->id;
        snapshot.loras = entry.loras;
        snapshot.phase = entry.phase;
        snapshot.device_indices = entry.slot->spec.device_indices;
        snapshot.max_model_len = handle ? handle->max_model_len : entry.slot->spec.max_model_len;
        snapshot.created = entry.slot->created;
        snapshot.sampling_defaults = entry.slot->spec.sampling_defaults;
        snapshot.has_vision = handle && handle->engine ? handle->engine->has_vision() : false;
        snapshot.is_healthy = handle && handle->engine ? handle->engine->is_healthy() : true;
        snapshot.vision_grid =
            handle && handle->engine ? handle->engine->vision_grid() : vision::GridSpec{};
        snapshot.parked_bytes = entry.parked_bytes;
        {
            std::lock_guard slot_lock(entry.slot->mu);
            snapshot.active_pins = entry.slot->busy;
        }
        if (handle && entry.phase == ModelPhase::ready) {
            if (scheduler) snapshot.queue = scheduler->stats();
            if (handle->engine) snapshot.live = handle->engine->live_stats();
        }
        out.push_back(std::move(snapshot));
    }
    return out;
}

std::optional<ModelSnapshot> ModelRouter::find(std::string_view id) const {
    for (ModelSnapshot& snapshot : list()) {
        if (snapshot.id == id || std::ranges::find(snapshot.loras, id) != snapshot.loras.end()) {
            return std::move(snapshot);
        }
    }
    return std::nullopt;
}

std::optional<MemoryMap> ModelRouter::memory_map(std::string_view id) const {
    const SlotPin slot_pin = pin_slot(id, true);
    if (!slot_pin || !slot_pin.handle()->engine) return std::nullopt;
    return slot_pin.handle()->engine->memory_map();
}

RouterStatus ModelRouter::load(std::string_view id, CancelToken cancel) {
    return acquire(id, cancel).status;
}

RouterStatus ModelRouter::unload(std::string_view id, CancelToken cancel,
                                 std::optional<double> timeout_s) {
    OpScope op_scope(*this, true);
    if (!op_scope) return {RouterError::server_draining, "server is draining"};
    std::shared_ptr<ModelSlot> target;
    std::shared_ptr<ModelHandle> old_parked;
    std::size_t pb = 0;
    {
        std::unique_lock lk(router_mu_);
        target = find_slot_locked(id);
        if (!target) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (target->state == ModelPhase::unloaded) return {RouterError::none, {}};
        if (target->state == ModelPhase::loading || target->state == ModelPhase::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        if (target->state == ModelPhase::parked) {
            pb = target->parked_bytes;
            old_parked = std::move(target->handle);
        }
        target->state = ModelPhase::draining;
    }
    if (old_parked) {
        close_handle_outside_lock(old_parked);
        {
            std::lock_guard lk(router_mu_);
            free_parked_bytes_locked(pb);
            reset_unloaded_locked(*target);
        }
        router_cv_->notify_all();
        return {RouterError::none, {}};
    }
    return evict_or_park_victim(target, DrainMode::unload, cancel, timeout_s);
}

RouterStatus ModelRouter::sleep(std::string_view id, CancelToken cancel,
                                std::optional<double> timeout_s) {
    if (!supports_vmm_park_) {
        return {RouterError::unsupported, "VMM RAM parking is unsupported on this platform"};
    }
    if (opts_.ram_park_budget_bytes == 0) {
        return {RouterError::unsupported,
                "RAM parking is disabled (configure --model-cache to enable)"};
    }
    OpScope op_scope(*this);
    if (!op_scope) return {RouterError::server_draining, "server is draining"};
    std::shared_ptr<ModelSlot> target;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        target = find_slot_locked(id);
        if (!target) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (target->state == ModelPhase::parked) return {RouterError::none, {}};
        if (target->state != ModelPhase::ready) return {RouterError::busy, "model is not ready"};
        target->state = ModelPhase::draining;
    }

    std::shared_ptr<ModelHandle> handle;
    const RouterStatus dr = drain_and_detach_slot(target, DrainMode::park, cancel, timeout_s, handle);
    if (!dr.ok()) return dr;
    if (!handle || !handle->engine) {
        {
            std::lock_guard lk(router_mu_);
            if (!closed_) target->state = ModelPhase::unloaded;
        }
        router_cv_->notify_all();
        return {RouterError::unsupported, "engine missing"};
    }
    auto restore_or_unload = [&](RouterStatus err) -> RouterStatus {
        bool aborted = false;
        {
            std::lock_guard lk(router_mu_);
            if (draining_ || closing_ || closed_) {
                aborted = true;
            } else {
                target->handle = std::move(handle);
                target->state = ModelPhase::ready;
            }
        }
        if (aborted) {
            complete_unload(target, handle);
            return {RouterError::server_draining, "server is draining"};
        }
        router_cv_->notify_all();
        return err;
    };
    if (!handle->engine->can_sleep_to_ram()) {
        return restore_or_unload(
            {RouterError::unsupported, "model runtime does not support RAM parking"});
    }

    const std::size_t vram_bytes = handle->engine->resident_vram_bytes();
    const std::size_t avail = mem_avail_bytes();
    std::size_t reserved = 0;
    bool aborted_for_drain = false;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            aborted_for_drain = true;
        } else if (vram_bytes > 0) {
            if (!try_reserve_ram_park_locked(vram_bytes, avail)) {
                target->handle = std::move(handle);
                target->state = ModelPhase::ready;
                router_cv_->notify_all();
                return {RouterError::busy, "RAM park budget or host RAM floor exceeded"};
            }
            reserved = vram_bytes;
        }
    }
    if (aborted_for_drain) {
        complete_unload(target, handle);
        return {RouterError::server_draining, "server is draining"};
    }

    if (handle->scheduler) handle->scheduler->close();
    bool slept = false;
    try {
        slept = handle->engine->sleep_to_ram(opts_.ram_floor_bytes);
    } catch (...) {
        slept = false;
    }

    if (!slept) {
        std::shared_ptr<engine::Scheduler> new_sched;
        try {
            new_sched = std::make_shared<engine::Scheduler>(
                *handle->engine, handle->fmt.stop_ids(), max_queue_.load(std::memory_order_acquire));
        } catch (...) {
            new_sched.reset();
        }
        std::shared_ptr<engine::Scheduler> old_sched;
        bool was_draining = false;
        {
            std::lock_guard lk(router_mu_);
            unreserve_ram_park_locked(reserved);
            if (draining_ || closing_ || closed_ || !new_sched) {
                was_draining = draining_ || closing_ || closed_;
            } else {
                old_sched = std::exchange(handle->scheduler, std::move(new_sched));
                target->handle = std::move(handle);
                target->state = ModelPhase::ready;
                router_cv_->notify_all();
            }
        }
        old_sched.reset();
        if (handle) {
            if (new_sched) {
                new_sched->close();
                new_sched.reset();
            }
            complete_unload(target, handle);
        }
        return was_draining
                   ? RouterStatus{RouterError::server_draining, "server is draining"}
                   : RouterStatus{RouterError::unsupported,
                                  "model runtime does not support RAM parking"};
    }

    return commit_parked_slot(target, handle, vram_bytes, reserved)
               ? RouterStatus{RouterError::none, {}}
               : RouterStatus{RouterError::server_draining, "server is draining"};
}

RouterStatus ModelRouter::wake(std::string_view id, CancelToken cancel) { return load(id, cancel); }

template <class Fn>
RouterStatus ModelRouter::for_each_drained_ready_slot(std::string_view id, CancelToken cancel,
                                                      std::optional<double> timeout_s, Fn&& fn) {
    OpScope op_scope(*this);
    if (!op_scope) return {RouterError::server_draining, "server is draining"};
    const bool explicit_target = !id.empty();
    std::vector<std::shared_ptr<ModelSlot>> targets;
    {
        std::lock_guard lk(router_mu_);
        if (!explicit_target) {
            targets = catalog_;
        } else if (auto s = find_slot_locked(id)) {
            targets.push_back(std::move(s));
        } else {
            return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        }
    }
    for (const auto& s : targets) {
        {
            std::lock_guard lk(router_mu_);
            if (draining_ || closing_ || closed_) {
                return {RouterError::server_draining, "server is draining"};
            }
            if (s->state != ModelPhase::ready || !s->handle) {
                if (explicit_target) {
                    return {RouterError::busy,
                            "model '" + s->id + "' is not ready (state=" +
                                std::string(name_of(s->state)) + ")"};
                }
                continue;
            }
            s->state = ModelPhase::draining;
        }
        std::shared_ptr<ModelHandle> handle;
        auto restore_scope = core::ScopeExit([&]() noexcept {
            std::shared_ptr<ModelHandle> to_drop;
            {
                std::lock_guard lk(router_mu_);
                if (handle) {
                    if (!closing_ && !closed_) s->handle = std::move(handle);
                    else to_drop = std::move(handle);
                }
                if (s->state == ModelPhase::draining && !closing_ && !closed_ && s->handle) {
                    s->state = ModelPhase::ready;
                }
            }
            close_handle_outside_lock(to_drop);
            router_cv_->notify_all();
        });
        const RouterStatus dr = drain_and_detach_slot(s, DrainMode::park, cancel, timeout_s, handle);
        if (!dr.ok()) return dr;
        if (handle) fn(*handle);
    }
    return {RouterError::none, {}};
}

RouterStatus ModelRouter::clear_caches(std::string_view id, tier::TierMask mask, CancelToken cancel,
                                       std::optional<double> timeout_s) {
    return for_each_drained_ready_slot(id, cancel, timeout_s, [mask](ModelHandle& handle) {
        if (handle.engine) handle.engine->clear_caches(mask);
        handle.grammar.clear_cache();
    });
}

RouterStatus ModelRouter::force_park_caches(std::string_view id, std::size_t* parked_out,
                                            CancelToken cancel, std::optional<double> timeout_s) {
    std::size_t total = 0;
    auto write_total = core::ScopeExit([&]() noexcept {
        if (parked_out != nullptr) *parked_out = total;
    });
    return for_each_drained_ready_slot(id, cancel, timeout_s, [&total](ModelHandle& handle) {
        if (handle.engine) total += handle.engine->flush_kv_to_disk();
    });
}

std::vector<LoraAdapterSpec> ModelRouter::configured_loras(std::string_view id) const {
    std::lock_guard lk(router_mu_);
    const auto s = find_slot_locked(id);
    return s ? s->spec.engine_options.loras : std::vector<LoraAdapterSpec>{};
}

RouterStatus ModelRouter::add_lora(
    std::string_view id, LoraAdapterSpec adapter, std::size_t max_adapters, bool* duplicate_out,
    FunctionRef<bool(std::filesystem::path&, int&, std::string&)> revalidate_path,
    int* revalidate_status_out, CancelToken cancel, std::optional<double> timeout_s) {
    if (duplicate_out != nullptr) *duplicate_out = false;
    if (revalidate_status_out != nullptr) *revalidate_status_out = 0;
    OpScope op_scope(*this);
    if (!op_scope) return {RouterError::server_draining, "server is draining"};
    std::shared_ptr<ModelSlot> slot;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        slot = find_slot_locked(id);
    }
    if (!slot) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
    std::lock_guard lora_lk(slot->lora_mu);
    std::vector<LoraAdapterSpec> loras;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        loras = slot->spec.engine_options.loras;
    }
    for (const LoraAdapterSpec& existing : loras) {
        if (existing.id == adapter.id) {
            if (duplicate_out != nullptr) *duplicate_out = true;
            return {RouterError::busy, "duplicate adapter_id '" + adapter.id + "'"};
        }
    }
    if (loras.size() >= max_adapters) {
        return {RouterError::unsupported,
                "maximum of " + std::to_string(max_adapters) + " stacked LoRA adapters exceeded"};
    }
    if (revalidate_path) {
        std::filesystem::path rechecked;
        int recheck_status = 400;
        std::string recheck_error;
        if (!revalidate_path(rechecked, recheck_status, recheck_error)) {
            if (revalidate_status_out != nullptr) *revalidate_status_out = recheck_status;
            return {RouterError::unsupported, std::move(recheck_error)};
        }
        adapter.path = std::move(rechecked);
    }
    loras.push_back(std::move(adapter));
    return reload_with_loras_serialized(slot, std::move(loras), cancel, timeout_s);
}

RouterStatus ModelRouter::remove_lora(std::string_view id, std::string_view adapter_id,
                                      bool* missing_out, CancelToken cancel,
                                      std::optional<double> timeout_s) {
    if (missing_out != nullptr) *missing_out = false;
    OpScope op_scope(*this);
    if (!op_scope) return {RouterError::server_draining, "server is draining"};
    std::shared_ptr<ModelSlot> slot;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        slot = find_slot_locked(id);
    }
    if (!slot) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
    std::lock_guard lora_lk(slot->lora_mu);
    std::vector<LoraAdapterSpec> loras;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        loras = slot->spec.engine_options.loras;
    }
    const std::size_t before = loras.size();
    loras.erase(std::remove_if(loras.begin(), loras.end(),
                               [&](const LoraAdapterSpec& l) { return l.id == adapter_id; }),
                loras.end());
    if (loras.size() == before) {
        if (missing_out != nullptr) *missing_out = true;
        return {RouterError::unknown_model,
                "unknown adapter_id '" + std::string(adapter_id) + "'"};
    }
    return reload_with_loras_serialized(slot, std::move(loras), cancel, timeout_s);
}

RouterStatus ModelRouter::reload_with_loras(std::string_view id, std::vector<LoraAdapterSpec> loras,
                                            CancelToken cancel, std::optional<double> timeout_s) {
    OpScope op_scope(*this);
    if (!op_scope) return {RouterError::server_draining, "server is draining"};
    std::shared_ptr<ModelSlot> slot;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        slot = find_slot_locked(id);
    }
    if (!slot) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
    std::lock_guard lora_lk(slot->lora_mu);
    return reload_with_loras_serialized(slot, std::move(loras), cancel, timeout_s);
}

RouterStatus ModelRouter::reload_with_loras_serialized(const std::shared_ptr<ModelSlot>& slot,
                                                       std::vector<LoraAdapterSpec> loras,
                                                       CancelToken cancel,
                                                       std::optional<double> timeout_s) {
    std::unique_lock names_lk(lora_names_mu_, std::defer_lock);
    if (slot->spec.engine_options.lora_mode == LoraMode::dynamic && !names_lk.try_lock()) {
        return {RouterError::busy, "another adapter change is in progress"};
    }
    std::shared_ptr<ModelHandle> old_handle;
    ModelSpec prev_spec{};
    ModelSpec next_spec{};
    std::size_t parked_pb = 0;
    {
        std::unique_lock lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        if (slot->state == ModelPhase::loading || slot->state == ModelPhase::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        if (slot->spec.engine_options.lora_mode == LoraMode::dynamic) {
            for (const LoraAdapterSpec& lora : loras) {
                const auto owner = find_served_locked(lora.id);
                if (owner && (owner != slot || lora.id == slot->id)) {
                    return {RouterError::unsupported, "name is already served: '" + lora.id + "'"};
                }
            }
        }
        if (slot->state != ModelPhase::ready) {
            if (slot->state == ModelPhase::parked) {
                parked_pb = slot->parked_bytes;
                old_handle = std::move(slot->handle);
                slot->state = ModelPhase::draining;
            }
            slot->spec.engine_options.loras = std::move(loras);
            lk.unlock();
            if (old_handle) {
                close_handle_outside_lock(old_handle);
                {
                    std::lock_guard lk2(router_mu_);
                    free_parked_bytes_locked(parked_pb);
                    reset_unloaded_locked(*slot);
                }
                router_cv_->notify_all();
            }
            return {RouterError::none, {}};
        }
        if (!load_model_) {
            return {RouterError::unsupported, "model loader not configured for LoRA reload"};
        }
        prev_spec = slot->spec;
        next_spec = slot->spec;
        next_spec.engine_options.loras = loras;
        slot->state = ModelPhase::draining;
    }

    const RouterStatus dr =
        drain_and_detach_slot(slot, DrainMode::reload, cancel, timeout_s, old_handle);
    if (!dr.ok()) return dr;
    close_handle_outside_lock(old_handle);

    const RouterStatus next_st = open_and_commit_slot(slot, next_spec, std::move(loras), false, nullptr);
    if (next_st.ok() || next_st.error == RouterError::server_draining) return next_st;

    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            reset_unloaded_locked(*slot);
            router_cv_->notify_all();
            return {RouterError::server_draining, "server is draining"};
        }
    }

    const RouterStatus restore_st =
        open_and_commit_slot(slot, prev_spec, std::nullopt, false, nullptr);
    if (restore_st.ok()) return next_st;
    if (restore_st.error == RouterError::server_draining) return restore_st;

    {
        std::lock_guard lk(router_mu_);
        reset_unloaded_locked(*slot);
        slot->last_error = next_st.detail;
        ++slot->error_epoch;
    }
    router_cv_->notify_all();
    return next_st;
}

std::vector<SlotPin> ModelRouter::pin_all_slots(bool ready_only) const {
    std::vector<SlotPin> pins;
    std::lock_guard lock(router_mu_);
    pins.reserve(catalog_.size());
    for (const auto& slot : catalog_) {
        if (auto pin = SlotPin::pin_locked(slot, ready_only, closing_ || closed_)) {
            pins.push_back(std::move(pin));
        }
    }
    return pins;
}

template <class Fn>
void ModelRouter::for_each_pinned_slot(bool ready_only, Fn&& fn) const {
    for (const SlotPin& pin : pin_all_slots(ready_only)) {
        if (!fn(pin)) break;
    }
}

bool ModelRouter::cancel_request(std::string_view id, CancelReason reason) {
    if (id.empty()) return false;
    bool cancelled = false;
    for_each_pinned_slot(false, [&](const SlotPin& pin) {
        if (pin.scheduler() && pin.scheduler()->cancel_by_id(id, reason)) {
            cancelled = true;
            return false;
        }
        return true;
    });
    return cancelled;
}

void ModelRouter::cancel_all_requests(CancelReason reason) noexcept {
    try {
        for_each_pinned_slot(false, [&](const SlotPin& pin) {
            if (!pin.scheduler()) return true;
            for (const engine::JobSnapshot& snapshot : pin.scheduler()->in_flight()) {
                (void)pin.scheduler()->cancel_by_id(snapshot.job_id, reason);
            }
            return true;
        });
    } catch (...) {
    }
}

std::vector<engine::JobSnapshot> ModelRouter::in_flight_requests() const {
    std::vector<engine::JobSnapshot> out;
    for_each_pinned_slot(false, [&](const SlotPin& pin) {
        if (!pin.scheduler()) return true;
        for (engine::JobSnapshot& snapshot : pin.scheduler()->in_flight()) {
            if (snapshot.model_id.empty()) snapshot.model_id = pin.handle()->model_id;
            out.push_back(std::move(snapshot));
        }
        return true;
    });
    return out;
}

void ModelRouter::set_max_queue(int max_queue) noexcept {
    const int clamped = std::max(0, max_queue);
    max_queue_.store(clamped, std::memory_order_release);
    try {
        for_each_pinned_slot(false, [clamped](const SlotPin& pin) {
            if (pin.scheduler()) pin.scheduler()->set_max_queue(clamped);
            return true;
        });
    } catch (...) {
    }
}

int ModelRouter::active_max_batch() const noexcept {
    std::lock_guard lk(router_mu_);
    int limit = 1;
    bool any_ready = false;
    for (const auto& s : catalog_) {
        if (s->state == ModelPhase::ready && s->handle && s->handle->engine) {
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
    const int prev_override = max_batch_override_.load(std::memory_order_acquire);
    std::size_t ready_n = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelPhase::ready && s->handle && s->handle->engine) {
            if (max_batch > std::max(1, s->handle->engine->max_batch())) return false;
            ++ready_n;
        }
    }
    if (ready_n == 0 && max_batch != 1) return false;
    for (std::size_t i = 0; i < catalog_.size(); ++i) {
        const auto& s = catalog_[i];
        if (s->state != ModelPhase::ready || !s->handle || !s->handle->engine) continue;
        const int clamped = std::min(max_batch, std::max(1, s->handle->engine->max_batch()));
        if (!s->handle->engine->set_max_batch_limit(clamped)) {
            for (std::size_t j = 0; j < i; ++j) {
                const auto& prev_s = catalog_[j];
                if (prev_s->state != ModelPhase::ready || !prev_s->handle ||
                    !prev_s->handle->engine) {
                    continue;
                }
                const int cap = std::max(1, prev_s->handle->engine->max_batch());
                const int restore = prev_override > 0 ? std::min(prev_override, cap) : cap;
                (void)prev_s->handle->engine->set_max_batch_limit(restore);
            }
            return false;
        }
    }
    max_batch_override_.store(max_batch, std::memory_order_release);
    return true;
}

int ModelRouter::ready_count() const noexcept {
    std::lock_guard lk(router_mu_);
    int count = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelPhase::ready &&
            (!s->handle || !s->handle->engine || s->handle->engine->is_healthy())) {
            ++count;
        }
    }
    return count;
}

bool ModelRouter::has_unhealthy_model() const noexcept {
    std::lock_guard lk(router_mu_);
    for (const auto& s : catalog_) {
        if (s->state == ModelPhase::ready && s->handle && s->handle->engine &&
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
        if (s->state != ModelPhase::unloaded || s->error_epoch == 0 || s->last_error.empty()) {
            return false;
        }
    }
    return true;
}

void ModelRouter::start_drain() noexcept {
    {
        std::lock_guard lk(router_mu_);
        draining_ = true;
        drain_abort_.store(true, std::memory_order_release);
        wake_all_slot_drains_locked();
    }
    router_cv_->notify_all();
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
        router_cv_->wait(lk, [&] { return closed_; });
        return;
    }
    watchdog_cv_.notify_all();
    if (to_join.joinable()) to_join.join();

    {
        std::unique_lock lk(router_mu_);
        draining_ = true;
        closing_ = true;
        drain_abort_.store(true, std::memory_order_release);
        wake_all_slot_drains_locked();
        router_cv_->notify_all();
        ops_cv_.wait(lk, [&] { return in_flight_ops_ == 0; });
    }

    const std::size_t n = catalog_.size();
    for (std::size_t i = 0; i < n; ++i) {
        std::shared_ptr<ModelSlot> slot;
        std::shared_ptr<ModelHandle> h;
        {
            std::lock_guard lk(router_mu_);
            slot = catalog_[i];
            h = std::move(slot->handle);
            slot->parked_bytes = 0;
            slot->state = ModelPhase::unloaded;
        }
        if (slot) {
            std::unique_lock slk(slot->mu);
            slot->drain_cv.wait(slk, [&] { return slot->read_refs == 0; });
        }
        if (h) {
            std::shared_ptr<engine::Scheduler> sc = h->scheduler;
            if (sc) {
                try {
                    sc->close();
                } catch (...) {
                }
            }
            if (h->engine && !h->engine->is_parked()) {
                try {
                    (void)h->engine->flush_kv_to_disk();
                } catch (...) {
                }
            }
            sc.reset();
            h.reset();
        }
    }

    {
        std::lock_guard lk(router_mu_);
        card_owner_.clear();
        ram_park_reserved_bytes_ = 0;
        parked_total_bytes_.store(0, std::memory_order_release);
        closed_ = true;
        wake_all_slot_drains_locked();
    }
    router_cv_->notify_all();
}

std::size_t ModelRouter::mem_avail_bytes() const noexcept {
    if (opts_.mem_avail_override) {
        return opts_.mem_avail_override->load(std::memory_order_acquire);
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

            while (parked_total_bytes_.load(std::memory_order_acquire) > 0 &&
                   mem_avail_bytes() < opts_.ram_floor_bytes) {
                {
                    std::lock_guard check_lk(watchdog_mu_);
                    if (stop_watchdog_) break;
                }
                OpScope op_scope(*this, true);
                if (!op_scope) break;

                std::shared_ptr<ModelSlot> oldest;
                std::shared_ptr<ModelHandle> evicted_handle;
                std::size_t pb = 0;
                {
                    std::lock_guard lk(router_mu_);
                    for (const auto& s : catalog_) {
                        if (s->state != ModelPhase::parked) continue;
                        if (!oldest || s->last_used_tick < oldest->last_used_tick) oldest = s;
                    }
                    if (oldest) {
                        pb = oldest->parked_bytes;
                        evicted_handle = std::move(oldest->handle);
                        oldest->state = ModelPhase::draining;
                    }
                }
                if (!oldest) break;
                close_handle_outside_lock(evicted_handle);
                {
                    std::lock_guard lk(router_mu_);
                    free_parked_bytes_locked(pb);
                    reset_unloaded_locked(*oldest);
                }
                router_cv_->notify_all();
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

#include "serve/router.h"

#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"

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
    ModelState state = ModelState::unloaded;
    uint64_t last_used_tick = 0;
    std::size_t parked_bytes = 0;
    int64_t created = 0;
    std::string last_error;
    uint64_t error_epoch = 0;
    std::shared_ptr<ModelHandle> handle;
    std::weak_ptr<std::condition_variable> router_cv;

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

uint64_t hash_bytes(uint64_t h, std::string_view s) noexcept {
    h = math::hash_combine(h, static_cast<uint64_t>(s.size()));
    for (unsigned char c : s) {
        h = (h ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
    }
    return math::splitmix64(h);
}

void compute_model_spec_hashes(const ModelSpec& spec, const Engine& engine,
                               uint64_t& model_hash_out, uint64_t& edit_hash_out) noexcept {
    uint64_t mh = 0x5E991A004D4F444CULL;
    mh = hash_bytes(mh, spec.id);
    try {
        mh = hash_bytes(mh, os::path_utf8(spec.engine_options.model_path));
        for (const LoraAdapterSpec& l : spec.engine_options.loras) {
            mh = hash_bytes(mh, l.id);
            mh = hash_bytes(mh, os::path_utf8(l.path));
            mh = math::hash_combine(mh, static_cast<uint64_t>(std::bit_cast<uint32_t>(l.strength)));
            mh = math::hash_combine(mh, static_cast<uint64_t>(spec.engine_options.lora_mode));
        }
    } catch (...) {
    }

    uint64_t eh = 0;
    bool has_edit = false;
    const edit::Settings& es = spec.engine_options.edit;
    try {
        if (es.ablation_path.has_value() && !es.ablation_path->empty()) {
            has_edit = true;
            eh = hash_bytes(eh ^ 0xA81A710BULL, os::path_utf8(*es.ablation_path));
        }
        if (es.steer_path.has_value() && !es.steer_path->empty()) {
            has_edit = true;
            eh = hash_bytes(eh ^ 0x57EE4001ULL, os::path_utf8(*es.steer_path));
            eh = math::hash_combine(eh, static_cast<uint64_t>(std::bit_cast<uint32_t>(es.steer_scale)));
        }
        if (!es.control_vectors.empty()) {
            has_edit = true;
            for (const edit::ControlVector& cv : es.control_vectors) {
                eh = hash_bytes(eh ^ 0xC7EC7002ULL, os::path_utf8(cv.path));
                eh = math::hash_combine(eh, static_cast<uint64_t>(std::bit_cast<uint32_t>(cv.scale)));
            }
            eh = math::hash_combine(eh, static_cast<uint64_t>(static_cast<uint32_t>(es.control_layer_start)));
            eh = math::hash_combine(eh, static_cast<uint64_t>(static_cast<uint32_t>(es.control_layer_end)));
        }
    } catch (...) {
    }

    try {
        const LiveStats st = engine.live_stats();
        for (const LoraAdapterInfo& l : st.active_loras) {
            mh = hash_bytes(mh ^ 0x104A104AULL, l.id);
            mh = hash_bytes(mh, l.path_utf8);
            mh = math::hash_combine(mh, static_cast<uint64_t>(std::bit_cast<uint32_t>(l.strength)));
            mh = math::hash_combine(mh, static_cast<uint64_t>(l.mode));
        }
        if (st.edit_kind != edit::Kind::none) {
            has_edit = true;
            eh = math::hash_combine(eh ^ 0xED17ED17ULL, static_cast<uint64_t>(st.edit_kind));
        }
    } catch (...) {
    }

    model_hash_out = mh != 0 ? mh : 1ULL;
    edit_hash_out = has_edit ? (eh != 0 ? eh : 1ULL) : 0ULL;
}

class SlotPin {
  public:
    SlotPin() noexcept = default;
    SlotPin(std::shared_ptr<ModelSlot> slot, std::shared_ptr<ModelHandle> handle,
                  std::shared_ptr<Scheduler> scheduler) noexcept
        : slot_(std::move(slot)), handle_(std::move(handle)), scheduler_(std::move(scheduler)) {}
    ~SlotPin() noexcept { release(); }

    SlotPin(const SlotPin&) = delete;
    SlotPin& operator=(const SlotPin&) = delete;
    SlotPin(SlotPin&& other) noexcept
        : slot_(std::move(other.slot_)),
          handle_(std::move(other.handle_)),
          scheduler_(std::move(other.scheduler_)) {}
    SlotPin& operator=(SlotPin&& other) noexcept {
        if (this != &other) {
            release();
            slot_ = std::move(other.slot_);
            handle_ = std::move(other.handle_);
            scheduler_ = std::move(other.scheduler_);
        }
        return *this;
    }

    static SlotPin acquire_locked(const std::shared_ptr<ModelSlot>& slot,
                                        bool ready_only, bool router_closing) noexcept {
        if (router_closing || !slot || !slot->handle) return {};
        if (ready_only && slot->state != ModelState::ready) return {};
        if (!ready_only && slot->state != ModelState::ready &&
            slot->state != ModelState::draining) {
            return {};
        }
        std::shared_ptr<ModelHandle> h = slot->handle;
        std::shared_ptr<Scheduler> sc = h ? h->scheduler : nullptr;
        {
            std::lock_guard slk(slot->mu);
            ++slot->read_refs;
        }
        return SlotPin(slot, std::move(h), std::move(sc));
    }

    explicit operator bool() const noexcept { return handle_ != nullptr; }
    const std::shared_ptr<ModelHandle>& handle() const noexcept { return handle_; }
    const std::shared_ptr<Scheduler>& scheduler() const noexcept { return scheduler_; }

    void release() noexcept {
        if (!slot_) return;
        scheduler_.reset();
        handle_.reset();
        bool notify_drain = false;
        bool notify_router = false;
        {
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

  private:
    std::shared_ptr<ModelSlot> slot_;
    std::shared_ptr<ModelHandle> handle_;
    std::shared_ptr<Scheduler> scheduler_;
};

void erase_card_owners_locked(std::unordered_map<int, std::string>& card_owner,
                              const ModelSlot& slot) noexcept {
    for (int dev : slot.spec.device_indices) {
        if (const auto it = card_owner.find(dev); it != card_owner.end() && it->second == slot.id) {
            card_owner.erase(it);
        }
    }
}

void destroy_handle_outside_lock(std::shared_ptr<ModelHandle>& handle) noexcept {
    if (!handle) return;
    std::shared_ptr<Scheduler> sc = handle->scheduler;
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
      scheduler(std::make_shared<Scheduler>(*engine, fmt.stop_ids(), max_queue)) {}

ModelHandle::~ModelHandle() {
    if (scheduler) scheduler->close();
}

ModelPin::ModelPin(std::shared_ptr<ModelSlot> slot,
                       std::shared_ptr<ModelHandle> handle) noexcept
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
    const auto names = dynamic_lora_names(slot_->spec);
    const auto it = std::ranges::find(names, served_name);
    if (it == names.end()) return std::nullopt;
    return static_cast<int32_t>(it - names.begin());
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
                throw std::invalid_argument("--lora name is already served: " + name);
            }
        }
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
        router.router_cv_->notify_all();
    }
};

struct ModelRouter::ScopedOpGuard {
    ModelRouter& router;
    bool active = false;

    explicit ScopedOpGuard(ModelRouter& r, bool allow_during_drain = false) noexcept : router(r) {
        std::lock_guard lk(router.router_mu_);
        if (router.closing_ || router.closed_ || (!allow_during_drain && router.draining_)) return;
        ++router.in_flight_ops_;
        active = true;
    }

    ~ScopedOpGuard() noexcept {
        if (!active) return;
        std::lock_guard lk(router.router_mu_);
        if (router.in_flight_ops_ > 0) --router.in_flight_ops_;
        if (router.in_flight_ops_ == 0) router.ops_cv_.notify_all();
    }

    ScopedOpGuard(const ScopedOpGuard&) = delete;
    ScopedOpGuard& operator=(const ScopedOpGuard&) = delete;

    explicit operator bool() const noexcept { return active; }
};

ModelRouter::ModelRouter(std::vector<ModelSpec> specs, RouterOptions options, ModelLoaderFn factory)
    : opts_(std::move(options)),
      factory_(std::move(factory)),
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
    const int clamped = std::min(override_limit, std::max(1, engine.max_batch()));
    (void)engine.set_max_batch_limit(clamped);
}

void ModelRouter::adopt_loaded(const std::string& id, std::unique_ptr<Engine> engine,
                               text::ChatFormat fmt) {
    if (!engine) throw std::invalid_argument("ModelRouter::adopt_loaded: engine is null");
    std::shared_ptr<ModelSlot> slot;
    ModelSpec spec_copy{};
    int64_t created_copy = 0;
    {
        std::lock_guard lk(router_mu_);
        slot = find_slot_locked(id);
        if (!slot) throw std::invalid_argument("ModelRouter::adopt_loaded: unknown model " + id);
        spec_copy = slot->spec;
        created_copy = slot->created;
    }
    apply_max_batch_override(*engine);
    uint64_t mh = 0;
    uint64_t eh = 0;
    compute_model_spec_hashes(spec_copy, *engine, mh, eh);
    auto handle = std::make_shared<ModelHandle>(
        spec_copy.id, spec_copy.device_indices, spec_copy.max_model_len, created_copy,
        spec_copy.sampling_defaults, std::move(engine), std::move(fmt),
        max_queue_.load(std::memory_order_acquire), mh, eh);

    std::shared_ptr<ModelHandle> old_handle;
    std::size_t old_parked = 0;
    {
        std::lock_guard lk(router_mu_);
        old_handle = std::move(slot->handle);
        old_parked = std::exchange(slot->parked_bytes, 0);
        if (old_parked > 0) {
            ram_park_reserved_bytes_ =
                ram_park_reserved_bytes_ >= old_parked ? (ram_park_reserved_bytes_ - old_parked) : 0;
            parked_total_bytes_.fetch_sub(
                std::min(old_parked, parked_total_bytes_.load(std::memory_order_acquire)),
                std::memory_order_acq_rel);
        }
        for (int dev : slot->spec.device_indices) card_owner_[dev] = slot->id;
        slot->handle = std::move(handle);
        slot->state = ModelState::ready;
        slot->last_used_tick = ++lru_clock_;
    }
    destroy_handle_outside_lock(old_handle);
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
        const auto names = dynamic_lora_names(slot->spec);
        if (std::ranges::find(names, name) != names.end()) return slot;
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
        if (other.state == ModelState::ready || other.state == ModelState::loading) continue;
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

void ModelRouter::wake_all_slot_drains_locked() noexcept {
    for (const auto& s : catalog_) {
        if (!s) continue;
        {
            std::lock_guard slk(s->mu);
        }
        s->drain_cv.notify_all();
    }
}

RouterResult ModelRouter::wait_slot_drained(const std::shared_ptr<ModelSlot>& slot,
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
                cancel.reason != nullptr
                    ? std::min(deadline, Clock::now() + std::chrono::milliseconds(15))
                    : deadline;
            slot->drain_cv.wait_until(lk, slice, pred);
        } else if (cancel.reason != nullptr) {
            slot->drain_cv.wait_for(lk, std::chrono::milliseconds(15), pred);
        } else {
            slot->drain_cv.wait(lk, pred);
        }
    }
}

RouterResult ModelRouter::evict_or_park_victim(const std::shared_ptr<ModelSlot>& victim,
                                               bool force_unload, CancelToken cancel,
                                               std::optional<double> timeout_s) {
    std::shared_ptr<ModelHandle> handle;
    for (;;) {
        const RouterResult dr = wait_slot_drained(victim, cancel, timeout_s);
        if (!dr.ok()) {
            {
                std::lock_guard lk(router_mu_);
                if (!closed_ && !closing_ && victim->state == ModelState::draining &&
                    victim->handle) {
                    victim->state = ModelState::ready;
                }
            }
            router_cv_->notify_all();
            return dr;
        }
        std::lock_guard lk(router_mu_);
        std::lock_guard slk(victim->mu);
        if (victim->busy == 0 && victim->read_refs == 0) {
            handle = std::move(victim->handle);
            break;
        }
    }

    if (!handle) {
        {
            std::lock_guard lk(router_mu_);
            erase_card_owners_locked(card_owner_, *victim);
            victim->parked_bytes = 0;
            victim->state = ModelState::unloaded;
        }
        router_cv_->notify_all();
        return {RouterError::none, {}};
    }

    bool parked = false;
    std::size_t vram_bytes = 0;
    std::size_t reserved = 0;
    if (!force_unload && opts_.ram_park_budget_bytes > 0 && supports_vmm_park_) {
        try {
            vram_bytes = handle->engine ? handle->engine->resident_vram_bytes() : 0;
            if (vram_bytes > 0) {
                const std::size_t avail = current_mem_avail_bytes();
                bool can_reserve = false;
                {
                    std::lock_guard lk(router_mu_);
                    if (!draining_ && !closing_ && !closed_ &&
                        vram_bytes <= opts_.ram_park_budget_bytes &&
                        ram_park_reserved_bytes_ <= opts_.ram_park_budget_bytes - vram_bytes &&
                        avail >= opts_.ram_floor_bytes &&
                        avail - opts_.ram_floor_bytes >= vram_bytes) {
                        ram_park_reserved_bytes_ += vram_bytes;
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
                        ram_park_reserved_bytes_ = ram_park_reserved_bytes_ >= reserved
                                                       ? (ram_park_reserved_bytes_ - reserved)
                                                       : 0;
                        reserved = 0;
                    }
                }
            }
        } catch (...) {
            if (reserved > 0) {
                std::lock_guard lk(router_mu_);
                ram_park_reserved_bytes_ = ram_park_reserved_bytes_ >= reserved
                                               ? (ram_park_reserved_bytes_ - reserved)
                                               : 0;
                reserved = 0;
            }
            parked = false;
        }
    }

    if (parked) {
        std::shared_ptr<ModelHandle> abort_destroy;
        {
            std::lock_guard lk(router_mu_);
            if (draining_ || closing_ || closed_) {
                abort_destroy = std::move(handle);
            } else {
                erase_card_owners_locked(card_owner_, *victim);
                victim->handle = std::move(handle);
                victim->parked_bytes = vram_bytes;
                parked_total_bytes_.fetch_add(vram_bytes, std::memory_order_acq_rel);
                victim->state = ModelState::parked;
            }
        }
        if (!abort_destroy) {
            router_cv_->notify_all();
            return {RouterError::none, {}};
        }
        destroy_handle_outside_lock(abort_destroy);
        {
            std::lock_guard lk(router_mu_);
            ram_park_reserved_bytes_ = ram_park_reserved_bytes_ >= reserved
                                           ? (ram_park_reserved_bytes_ - reserved)
                                           : 0;
            erase_card_owners_locked(card_owner_, *victim);
            victim->parked_bytes = 0;
            victim->state = ModelState::unloaded;
        }
        router_cv_->notify_all();
        return {RouterError::server_draining, "server is draining"};
    }

    destroy_handle_outside_lock(handle);
    {
        std::lock_guard lk(router_mu_);
        erase_card_owners_locked(card_owner_, *victim);
        victim->parked_bytes = 0;
        victim->state = ModelState::unloaded;
    }
    router_cv_->notify_all();
    return {RouterError::none, {}};
}

AcquireResult ModelRouter::try_acquire_ready(std::string_view id) {
    std::lock_guard lk(router_mu_);
    if (draining_ || closing_ || closed_) {
        return {{}, {RouterError::server_draining, "server is draining"}};
    }
    auto target = find_served_locked(id);
    if (!target) {
        return {{}, {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"}};
    }
    if (target->state == ModelState::ready && target->handle &&
        !has_conflicting_pending_swap_locked(*target)) {
        target->last_used_tick = ++lru_clock_;
        std::lock_guard slot_lk(target->mu);
        ++target->busy;
        return {ModelPin(target, target->handle), {RouterError::none, {}}};
    }
    return {{}, {RouterError::busy, "model is not immediately ready"}};
}

AcquireResult ModelRouter::acquire(std::string_view id, CancelToken cancel) {
    ScopedOpGuard op_guard(*this);
    if (!op_guard) {
        return {{}, {RouterError::server_draining, "server is draining"}};
    }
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
        if (target->state == ModelState::ready && target->handle &&
            !has_conflicting_pending_swap_locked(*target)) {
            target->last_used_tick = ++lru_clock_;
            std::lock_guard slot_lk(target->mu);
            ++target->busy;
            return {ModelPin(target, target->handle), {RouterError::none, {}}};
        }
    }

    PendingSwapGuard swap_guard(*this, target->id);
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
            if (target->state == ModelState::ready && target->handle) {
                if (!has_conflicting_pending_swap_locked(*target)) {
                    target->last_used_tick = ++lru_clock_;
                    std::lock_guard slot_lk(target->mu);
                    ++target->busy;
                    return {ModelPin(target, target->handle), {RouterError::none, {}}};
                }
            } else if (target->state == ModelState::unloaded ||
                       target->state == ModelState::parked) {
                swap_guard.register_locked();
                if (plan_victims_locked(target, victims)) {
                    was_parked = (target->state == ModelState::parked);
                    if (was_parked) {
                        parked_handle = std::move(target->handle);
                        parked_reserved_bytes = std::exchange(target->parked_bytes, 0);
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
                router_cv_->wait_until(lk, wait_until);
                if (draining_ || closing_ || closed_) {
                    return {{}, {RouterError::server_draining, "server is draining"}};
                }
                if (target->state == ModelState::unloaded && !target->last_error.empty() &&
                    target->error_epoch > entry_error_epoch) {
                    return {{}, {RouterError::load_failed, target->last_error}};
                }
                continue;
            }
        }

        bool committed_or_cleaned = false;
        bool poison_error = true;
        struct AcquireRollback {
            ModelRouter& self;
            const std::shared_ptr<ModelSlot>& target;
            const std::vector<std::shared_ptr<ModelSlot>>& victims;
            std::shared_ptr<ModelHandle>& parked_handle;
            std::size_t& parked_reserved_bytes;
            bool& done;
            bool& poison_error;

            ~AcquireRollback() noexcept {
                if (done) return;
                destroy_handle_outside_lock(parked_handle);
                {
                    std::lock_guard lk(self.router_mu_);
                    if (parked_reserved_bytes > 0) {
                        self.ram_park_reserved_bytes_ =
                            self.ram_park_reserved_bytes_ >= parked_reserved_bytes
                                ? (self.ram_park_reserved_bytes_ - parked_reserved_bytes)
                                : 0;
                        const std::size_t cur =
                            self.parked_total_bytes_.load(std::memory_order_acquire);
                        self.parked_total_bytes_.fetch_sub(std::min(cur, parked_reserved_bytes),
                                                           std::memory_order_acq_rel);
                        parked_reserved_bytes = 0;
                    }
                    erase_card_owners_locked(self.card_owner_, *target);
                    for (const auto& v : victims) {
                        if (v->state == ModelState::draining) {
                            if (v->handle && !self.closing_ && !self.closed_) {
                                v->state = ModelState::ready;
                                for (int dev : v->spec.device_indices) self.card_owner_[dev] = v->id;
                            } else {
                                erase_card_owners_locked(self.card_owner_, *v);
                                v->state = ModelState::unloaded;
                            }
                        }
                    }
                    target->handle.reset();
                    target->parked_bytes = 0;
                    target->state = ModelState::unloaded;
                    if (poison_error && !self.draining_ && !self.closing_ && !self.closed_) {
                        target->last_error = "failed evicting victim model";
                        ++target->error_epoch;
                    }
                }
                self.router_cv_->notify_all();
            }
        } rollback{*this, target, victims, parked_handle, parked_reserved_bytes,
                   committed_or_cleaned, poison_error};

        RouterResult evict_status{RouterError::none, {}};
        for (const auto& victim : victims) {
            const auto now = Clock::now();
            const double rem_s =
                now < deadline ? std::chrono::duration<double>(deadline - now).count() : 0.0;
            evict_status = evict_or_park_victim(victim, false, cancel, rem_s);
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
                    destroy_handle_outside_lock(parked_handle);
                }
            }
            if (parked_reserved_bytes > 0) {
                std::lock_guard lk(router_mu_);
                ram_park_reserved_bytes_ = ram_park_reserved_bytes_ >= parked_reserved_bytes
                                               ? (ram_park_reserved_bytes_ - parked_reserved_bytes)
                                               : 0;
                const std::size_t cur = parked_total_bytes_.load(std::memory_order_acquire);
                parked_total_bytes_.fetch_sub(std::min(cur, parked_reserved_bytes),
                                              std::memory_order_acq_rel);
                parked_reserved_bytes = 0;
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
                uint64_t mh = 0;
                uint64_t eh = 0;
                compute_model_spec_hashes(target->spec, *loaded.engine, mh, eh);
                committed = std::make_shared<ModelHandle>(
                    target->id, target->spec.device_indices, target->spec.max_model_len,
                    target->created, target->spec.sampling_defaults, std::move(loaded.engine),
                    std::move(loaded.fmt), max_queue_.load(std::memory_order_acquire), mh, eh);
            }
        } catch (const std::exception& e) {
            load_err = e.what();
        } catch (...) {
            load_err = "unknown error loading model";
        }

        if (committed) {
            std::shared_ptr<Scheduler> old_sched;
            bool drain_rejected = false;
            {
                std::unique_lock lk(router_mu_);
                if (!draining_ && !closing_ && !closed_) {
                    if (committed->engine) apply_max_batch_override(*committed->engine);
                    if (woken_sched) old_sched = std::exchange(committed->scheduler, std::move(woken_sched));
                    target->handle = committed;
                    target->parked_bytes = 0;
                    target->state = ModelState::ready;
                    target->last_used_tick = ++lru_clock_;
                    target->last_error.clear();
                    std::lock_guard slot_lk(target->mu);
                    ++target->busy;
                    committed_or_cleaned = true;
                    router_cv_->notify_all();
                    lk.unlock();
                    old_sched.reset();
                    return {ModelPin(target, std::move(committed)), {RouterError::none, {}}};
                }
                drain_rejected = true;
            }
            if (drain_rejected) {
                if (woken_sched) {
                    woken_sched->close();
                    woken_sched.reset();
                }
                destroy_handle_outside_lock(committed);
            }
        }

        if (woken_sched) {
            woken_sched->close();
            woken_sched.reset();
        }
        destroy_handle_outside_lock(parked_handle);
        destroy_handle_outside_lock(committed);

        bool was_draining = false;
        {
            std::lock_guard lk(router_mu_);
            if (parked_reserved_bytes > 0) {
                ram_park_reserved_bytes_ = ram_park_reserved_bytes_ >= parked_reserved_bytes
                                               ? (ram_park_reserved_bytes_ - parked_reserved_bytes)
                                               : 0;
                const std::size_t cur = parked_total_bytes_.load(std::memory_order_acquire);
                parked_total_bytes_.fetch_sub(std::min(cur, parked_reserved_bytes),
                                              std::memory_order_acq_rel);
                parked_reserved_bytes = 0;
            }
            erase_card_owners_locked(card_owner_, *target);
            target->handle.reset();
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
            was_draining = draining_ || closing_ || closed_;
            if (!load_err.empty()) {
                target->last_error = load_err;
                ++target->error_epoch;
            }
            committed_or_cleaned = true;
        }
        router_cv_->notify_all();
        if (!load_err.empty()) {
            return {{}, {RouterError::load_failed, load_err}};
        }
        return {{},
                {was_draining ? RouterError::server_draining : RouterError::load_failed,
                 "server is draining"}};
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
        ModelState state;
        std::size_t parked_bytes;
        SlotPin read_lease;
        std::vector<std::string> loras;
    };
    std::vector<RawSlot> raw;
    {
        std::lock_guard lk(router_mu_);
        raw.reserve(catalog_.size());
        for (const auto& s : catalog_) {
            raw.push_back(RawSlot{s, s->state, s->parked_bytes,
                                  SlotPin::acquire_locked(s, true, closing_ || closed_),
                                  dynamic_lora_names(s->spec)});
        }
    }
    std::vector<ModelSnapshot> out;
    out.reserve(raw.size());
    for (const RawSlot& r : raw) {
        const auto& h = r.read_lease.handle();
        const auto& sc = r.read_lease.scheduler();
        ModelSnapshot snap{};
        snap.id = r.slot->id;
        snap.loras = r.loras;
        snap.state = r.state;
        snap.device_indices = r.slot->spec.device_indices;
        snap.max_model_len = h ? h->max_model_len : r.slot->spec.max_model_len;
        snap.created = r.slot->created;
        snap.sampling_defaults = r.slot->spec.sampling_defaults;
        snap.has_vision = h && h->engine ? h->engine->has_vision() : false;
        snap.is_healthy = h && h->engine ? h->engine->is_healthy() : true;
        snap.vision_grid = h && h->engine ? h->engine->vision_grid() : image::GridSpec{};
        snap.parked_bytes = r.parked_bytes;
        {
            std::lock_guard slk(r.slot->mu);
            snap.active_leases = r.slot->busy;
        }
        if (h && r.state == ModelState::ready) {
            if (sc) snap.queue = sc->stats();
            if (h->engine) snap.live = h->engine->live_stats();
        }
        out.push_back(std::move(snap));
    }
    return out;
}

std::optional<ModelSnapshot> ModelRouter::find(std::string_view id) const {
    for (ModelSnapshot& snap : list()) {
        if (snap.id == id || std::ranges::find(snap.loras, id) != snap.loras.end()) {
            return std::move(snap);
        }
    }
    return std::nullopt;
}

std::optional<MemoryMap> ModelRouter::memory_map(std::string_view id) const {
    SlotPin read_lease;
    {
        std::lock_guard lk(router_mu_);
        if (const auto s = find_slot_locked(id)) {
            read_lease = SlotPin::acquire_locked(s, true, closing_ || closed_);
        }
    }
    if (!read_lease || !read_lease.handle()->engine) return std::nullopt;
    return read_lease.handle()->engine->memory_map();
}

RouterResult ModelRouter::load(std::string_view id, CancelToken cancel) {
    AcquireResult r = acquire(id, cancel);
    return r.status;
}

RouterResult ModelRouter::unload(std::string_view id, CancelToken cancel,
                                 std::optional<double> timeout_s) {
    ScopedOpGuard op_guard(*this, true);
    if (!op_guard) {
        return {RouterError::server_draining, "server is draining"};
    }
    std::shared_ptr<ModelSlot> target;
    std::shared_ptr<ModelHandle> old_parked;
    std::size_t pb = 0;
    {
        std::unique_lock lk(router_mu_);
        target = find_slot_locked(id);
        if (!target) return {RouterError::unknown_model, "unknown model '" + std::string(id) + "'"};
        if (target->state == ModelState::unloaded) return {RouterError::none, {}};
        if (target->state == ModelState::loading || target->state == ModelState::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        if (target->state == ModelState::parked) {
            pb = target->parked_bytes;
            old_parked = std::move(target->handle);
            target->state = ModelState::draining;
        } else {
            target->state = ModelState::draining;
        }
    }
    if (old_parked) {
        destroy_handle_outside_lock(old_parked);
        {
            std::lock_guard lk(router_mu_);
            ram_park_reserved_bytes_ =
                ram_park_reserved_bytes_ >= pb ? (ram_park_reserved_bytes_ - pb) : 0;
            const std::size_t cur = parked_total_bytes_.load(std::memory_order_acquire);
            parked_total_bytes_.fetch_sub(std::min(cur, pb), std::memory_order_acq_rel);
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
        }
        router_cv_->notify_all();
        return {RouterError::none, {}};
    }
    return evict_or_park_victim(target, true, cancel, timeout_s);
}

RouterResult ModelRouter::sleep(std::string_view id, CancelToken cancel,
                                std::optional<double> timeout_s) {
    if (!supports_vmm_park_) {
        return {RouterError::unsupported, "VMM RAM parking is unsupported on this platform"};
    }
    if (opts_.ram_park_budget_bytes == 0) {
        return {RouterError::unsupported,
                "RAM parking is disabled (configure --model-cache to enable)"};
    }
    ScopedOpGuard op_guard(*this);
    if (!op_guard) {
        return {RouterError::server_draining, "server is draining"};
    }
    std::shared_ptr<ModelSlot> target;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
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

    std::shared_ptr<ModelHandle> handle;
    bool aborted_for_drain = false;
    for (;;) {
        const RouterResult dr = wait_slot_drained(target, cancel, timeout_s);
        if (!dr.ok()) {
            {
                std::lock_guard lk(router_mu_);
                if (!closing_ && !closed_ && target->state == ModelState::draining &&
                    target->handle) {
                    target->state = ModelState::ready;
                }
            }
            router_cv_->notify_all();
            return dr;
        }
        std::lock_guard lk(router_mu_);
        aborted_for_drain = draining_ || closing_ || closed_;
        if (aborted_for_drain) {
            if (!closing_ && !closed_ && target->state == ModelState::draining && target->handle) {
                target->state = ModelState::ready;
            }
            break;
        }
        std::lock_guard slk(target->mu);
        if (target->busy == 0 && target->read_refs == 0) {
            handle = std::move(target->handle);
            break;
        }
    }
    if (aborted_for_drain) {
        router_cv_->notify_all();
        return {RouterError::server_draining, "server is draining"};
    }
    if (!handle || !handle->engine) {
        {
            std::lock_guard lk(router_mu_);
            if (!closed_) target->state = ModelState::unloaded;
        }
        router_cv_->notify_all();
        return {RouterError::unsupported, "engine missing"};
    }

    const std::size_t vram_bytes = handle->engine->resident_vram_bytes();
    const std::size_t avail = current_mem_avail_bytes();
    std::size_t reserved = 0;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            aborted_for_drain = true;
        } else if (vram_bytes > 0) {
            const bool fits_budget =
                vram_bytes <= opts_.ram_park_budget_bytes &&
                ram_park_reserved_bytes_ <= opts_.ram_park_budget_bytes - vram_bytes;
            const bool fits_floor =
                avail >= opts_.ram_floor_bytes && avail - opts_.ram_floor_bytes >= vram_bytes;
            if (!fits_budget || !fits_floor) {
                target->handle = std::move(handle);
                target->state = ModelState::ready;
                router_cv_->notify_all();
                return {RouterError::busy, "RAM park budget or host RAM floor exceeded"};
            }
            ram_park_reserved_bytes_ += vram_bytes;
            reserved = vram_bytes;
        }
    }
    if (aborted_for_drain) {
        destroy_handle_outside_lock(handle);
        {
            std::lock_guard lk(router_mu_);
            erase_card_owners_locked(card_owner_, *target);
            target->state = ModelState::unloaded;
        }
        router_cv_->notify_all();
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
        std::shared_ptr<Scheduler> new_sched;
        try {
            new_sched = std::make_shared<Scheduler>(
                *handle->engine, handle->fmt.stop_ids(), max_queue_.load(std::memory_order_acquire));
        } catch (...) {
            new_sched.reset();
        }
        std::shared_ptr<Scheduler> old_sched;
        bool was_draining = false;
        {
            std::lock_guard lk(router_mu_);
            ram_park_reserved_bytes_ =
                ram_park_reserved_bytes_ >= reserved ? (ram_park_reserved_bytes_ - reserved) : 0;
            if (draining_ || closing_ || closed_ || !new_sched) {
                was_draining = draining_ || closing_ || closed_;
            } else {
                old_sched = std::exchange(handle->scheduler, std::move(new_sched));
                target->handle = std::move(handle);
                target->state = ModelState::ready;
                router_cv_->notify_all();
            }
        }
        if (old_sched) old_sched.reset();
        if (handle) {
            if (new_sched) {
                new_sched->close();
                new_sched.reset();
            }
            destroy_handle_outside_lock(handle);
            {
                std::lock_guard lk(router_mu_);
                erase_card_owners_locked(card_owner_, *target);
                target->state = ModelState::unloaded;
            }
            router_cv_->notify_all();
        }
        if (was_draining) return {RouterError::server_draining, "server is draining"};
        return {RouterError::unsupported, "model runtime does not support RAM parking"};
    }

    bool drain_after_sleep = false;
    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            drain_after_sleep = true;
        } else {
            erase_card_owners_locked(card_owner_, *target);
            target->handle = std::move(handle);
            target->parked_bytes = vram_bytes;
            parked_total_bytes_.fetch_add(vram_bytes, std::memory_order_acq_rel);
            target->state = ModelState::parked;
        }
    }
    if (drain_after_sleep) {
        destroy_handle_outside_lock(handle);
        {
            std::lock_guard lk(router_mu_);
            ram_park_reserved_bytes_ =
                ram_park_reserved_bytes_ >= reserved ? (ram_park_reserved_bytes_ - reserved) : 0;
            erase_card_owners_locked(card_owner_, *target);
            target->parked_bytes = 0;
            target->state = ModelState::unloaded;
        }
        router_cv_->notify_all();
        return {RouterError::server_draining, "server is draining"};
    }
    router_cv_->notify_all();
    return {RouterError::none, {}};
}

RouterResult ModelRouter::wake(std::string_view id, CancelToken cancel) { return load(id, cancel); }

RouterResult ModelRouter::for_each_ready_engine(std::string_view id,
                                                const std::function<void(Engine&)>& fn,
                                                CancelToken cancel,
                                                std::optional<double> timeout_s) {
    ScopedOpGuard op_guard(*this);
    if (!op_guard) {
        return {RouterError::server_draining, "server is draining"};
    }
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
        {
            std::lock_guard lk(router_mu_);
            if (draining_ || closing_ || closed_) {
                return {RouterError::server_draining, "server is draining"};
            }
            if (s->state != ModelState::ready || !s->handle) {
                if (explicit_target) {
                    return {RouterError::busy,
                            "model '" + s->id + "' is not ready (state=" +
                                std::string(name_of(s->state)) + ")"};
                }
                continue;
            }
            s->state = ModelState::draining;
        }

        std::shared_ptr<ModelHandle> handle;
        struct Restore {
            ModelRouter& self;
            const std::shared_ptr<ModelSlot>& slot;
            std::shared_ptr<ModelHandle>& handle;
            ~Restore() noexcept {
                std::shared_ptr<ModelHandle> to_drop;
                {
                    std::lock_guard lk(self.router_mu_);
                    if (handle) {
                        if (!self.closing_ && !self.closed_) {
                            slot->handle = std::move(handle);
                        } else {
                            to_drop = std::move(handle);
                        }
                    }
                    if (slot->state == ModelState::draining && !self.closing_ && !self.closed_ &&
                        slot->handle) {
                        slot->state = ModelState::ready;
                    }
                }
                destroy_handle_outside_lock(to_drop);
                self.router_cv_->notify_all();
            }
        } guard{*this, s, handle};

        for (;;) {
            const RouterResult dr = wait_slot_drained(s, cancel, timeout_s);
            if (!dr.ok()) return dr;
            std::lock_guard lk(router_mu_);
            if (draining_ || closing_ || closed_) {
                return {RouterError::server_draining, "server is draining"};
            }
            std::lock_guard slk(s->mu);
            if (s->busy == 0 && s->read_refs == 0) {
                handle = std::move(s->handle);
                break;
            }
        }
        if (handle && handle->engine) fn(*handle->engine);
    }
    return {RouterError::none, {}};
}

RouterResult ModelRouter::clear_caches(std::string_view id, tier::TierMask mask, CancelToken cancel,
                                       std::optional<double> timeout_s) {
    return for_each_ready_engine(
        id, [mask](Engine& eng) { eng.clear_caches(mask); }, cancel, timeout_s);
}

RouterResult ModelRouter::force_park_caches(std::string_view id, std::size_t* parked_out,
                                            CancelToken cancel, std::optional<double> timeout_s) {
    std::size_t total = 0;
    const RouterResult r = for_each_ready_engine(
        id, [&](Engine& eng) { total += eng.flush_kv_to_disk(); }, cancel, timeout_s);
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
    const std::function<RouterResult(std::vector<LoraAdapterSpec>&)>& mutator, CancelToken cancel,
    std::optional<double> timeout_s) {
    ScopedOpGuard op_guard(*this);
    if (!op_guard) {
        return {RouterError::server_draining, "server is draining"};
    }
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
    const RouterResult mut_res = mutator(loras);
    if (!mut_res.ok()) return mut_res;
    return reload_with_loras_serialized(slot, std::move(loras), cancel, timeout_s);
}

RouterResult ModelRouter::reload_with_loras(std::string_view id, std::vector<LoraAdapterSpec> loras,
                                            CancelToken cancel, std::optional<double> timeout_s) {
    ScopedOpGuard op_guard(*this);
    if (!op_guard) {
        return {RouterError::server_draining, "server is draining"};
    }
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

RouterResult ModelRouter::reload_with_loras_serialized(const std::shared_ptr<ModelSlot>& slot,
                                                       std::vector<LoraAdapterSpec> loras,
                                                       CancelToken cancel,
                                                       std::optional<double> timeout_s) {
    std::shared_ptr<ModelHandle> old_handle;
    ModelSpec prev_spec{};
    ModelSpec next_spec{};
    bool was_ready = false;
    std::size_t parked_pb = 0;
    {
        std::unique_lock lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            return {RouterError::server_draining, "server is draining"};
        }
        if (slot->state == ModelState::loading || slot->state == ModelState::draining) {
            return {RouterError::busy, "model is currently transitioning"};
        }
        for (const LoraAdapterSpec& lora : loras) {
            if (slot->spec.engine_options.lora_mode != LoraMode::dynamic) break;
            const auto owner = find_served_locked(lora.id);
            if (owner && (owner != slot || lora.id == slot->id)) {
                return {RouterError::unsupported, "name is already served: '" + lora.id + "'"};
            }
        }
        if (slot->state != ModelState::ready) {
            if (slot->state == ModelState::parked) {
                parked_pb = slot->parked_bytes;
                old_handle = std::move(slot->handle);
                slot->state = ModelState::draining;
            }
            slot->spec.engine_options.loras = std::move(loras);
            lk.unlock();
            if (old_handle) {
                destroy_handle_outside_lock(old_handle);
                {
                    std::lock_guard lk2(router_mu_);
                    ram_park_reserved_bytes_ = ram_park_reserved_bytes_ >= parked_pb
                                                   ? (ram_park_reserved_bytes_ - parked_pb)
                                                   : 0;
                    const std::size_t cur = parked_total_bytes_.load(std::memory_order_acquire);
                    parked_total_bytes_.fetch_sub(std::min(cur, parked_pb),
                                                  std::memory_order_acq_rel);
                    slot->parked_bytes = 0;
                    slot->state = ModelState::unloaded;
                }
                router_cv_->notify_all();
            }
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

    bool aborted_for_drain = false;
    for (;;) {
        const RouterResult dr = wait_slot_drained(slot, cancel, timeout_s);
        if (!dr.ok()) {
            {
                std::lock_guard lk(router_mu_);
                if (!closing_ && !closed_ && slot->state == ModelState::draining && slot->handle) {
                    slot->state = ModelState::ready;
                }
            }
            router_cv_->notify_all();
            return dr;
        }
        std::lock_guard lk(router_mu_);
        aborted_for_drain = draining_ || closing_ || closed_;
        if (aborted_for_drain) {
            if (!closing_ && !closed_ && slot->state == ModelState::draining && slot->handle) {
                slot->state = ModelState::ready;
            }
            break;
        }
        std::lock_guard slk(slot->mu);
        if (slot->busy == 0 && slot->read_refs == 0) {
            old_handle = std::move(slot->handle);
            slot->state = ModelState::loading;
            break;
        }
    }
    if (aborted_for_drain) {
        router_cv_->notify_all();
        return {RouterError::server_draining, "server is draining"};
    }

    destroy_handle_outside_lock(old_handle);

    auto open_for = [&](const ModelSpec& sp) -> std::shared_ptr<ModelHandle> {
        LoadedModel loaded = factory_(sp);
        if (!loaded.engine) throw std::runtime_error("model factory returned null engine");
        apply_max_batch_override(*loaded.engine);
        uint64_t mh = 0;
        uint64_t eh = 0;
        compute_model_spec_hashes(sp, *loaded.engine, mh, eh);
        return std::make_shared<ModelHandle>(
            slot->id, sp.device_indices, sp.max_model_len, slot->created, sp.sampling_defaults,
            std::move(loaded.engine), std::move(loaded.fmt),
            max_queue_.load(std::memory_order_acquire), mh, eh);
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
            if (draining_ || closing_ || closed_) {
                rejected = std::move(committed);
            } else {
                if (committed->engine) apply_max_batch_override(*committed->engine);
                slot->spec.engine_options.loras = std::move(loras);
                slot->handle = std::move(committed);
                slot->state = ModelState::ready;
                slot->last_error.clear();
            }
        }
        if (rejected) {
            destroy_handle_outside_lock(rejected);
            {
                std::lock_guard lk(router_mu_);
                erase_card_owners_locked(card_owner_, *slot);
                slot->handle.reset();
                slot->state = ModelState::unloaded;
            }
            router_cv_->notify_all();
            return {RouterError::server_draining, "server is draining"};
        }
        router_cv_->notify_all();
        return {RouterError::none, {}};
    }

    {
        std::lock_guard lk(router_mu_);
        if (draining_ || closing_ || closed_) {
            erase_card_owners_locked(card_owner_, *slot);
            slot->handle.reset();
            slot->state = ModelState::unloaded;
            router_cv_->notify_all();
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
        if (restored && !draining_ && !closing_ && !closed_) {
            if (restored->engine) apply_max_batch_override(*restored->engine);
            slot->handle = std::move(restored);
            slot->state = ModelState::ready;
            router_cv_->notify_all();
            return {RouterError::load_failed, err};
        }
        if (restored) {
            rejected_restored = std::move(restored);
            drain_rejected = true;
        }
    }
    if (rejected_restored) destroy_handle_outside_lock(rejected_restored);
    {
        std::lock_guard lk(router_mu_);
        erase_card_owners_locked(card_owner_, *slot);
        slot->handle.reset();
        slot->state = ModelState::unloaded;
        if (!drain_rejected) {
            slot->last_error = err;
            ++slot->error_epoch;
        }
    }
    router_cv_->notify_all();
    if (drain_rejected) return {RouterError::server_draining, "server is draining"};
    return {RouterError::load_failed, err};
}

bool ModelRouter::cancel_request(std::string_view id, CancelReason reason) {
    if (id.empty()) return false;
    std::vector<SlotPin> leases;
    {
        std::lock_guard lk(router_mu_);
        leases.reserve(catalog_.size());
        for (const auto& s : catalog_) {
            if (auto rl = SlotPin::acquire_locked(s, false, closing_ || closed_)) {
                leases.push_back(std::move(rl));
            }
        }
    }
    for (const auto& rl : leases) {
        if (rl.scheduler() && rl.scheduler()->cancel_by_id(id, reason)) return true;
    }
    return false;
}

std::vector<JobSnapshot> ModelRouter::in_flight_requests() const {
    std::vector<SlotPin> leases;
    {
        std::lock_guard lk(router_mu_);
        leases.reserve(catalog_.size());
        for (const auto& s : catalog_) {
            if (auto rl = SlotPin::acquire_locked(s, false, closing_ || closed_)) {
                leases.push_back(std::move(rl));
            }
        }
    }
    std::vector<JobSnapshot> out;
    for (const auto& rl : leases) {
        if (!rl.scheduler()) continue;
        std::vector<JobSnapshot> sub = rl.scheduler()->in_flight();
        for (JobSnapshot& js : sub) {
            if (js.model_id.empty()) js.model_id = rl.handle()->model_id;
            out.push_back(std::move(js));
        }
    }
    return out;
}

void ModelRouter::set_max_queue(int max_queue) noexcept {
    const int clamped = std::max(0, max_queue);
    max_queue_.store(clamped, std::memory_order_release);
    const std::size_t n = catalog_.size();
    for (std::size_t i = 0; i < n; ++i) {
        SlotPin rl;
        {
            std::lock_guard lk(router_mu_);
            rl = SlotPin::acquire_locked(catalog_[i], false, closing_ || closed_);
        }
        if (rl && rl.scheduler()) rl.scheduler()->set_max_queue(clamped);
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
    const int prev_override = max_batch_override_.load(std::memory_order_acquire);
    std::size_t ready_n = 0;
    for (const auto& s : catalog_) {
        if (s->state == ModelState::ready && s->handle && s->handle->engine) {
            if (max_batch > std::max(1, s->handle->engine->max_batch())) return false;
            ++ready_n;
        }
    }
    if (ready_n == 0 && max_batch != 1) return false;
    for (std::size_t i = 0; i < catalog_.size(); ++i) {
        const auto& s = catalog_[i];
        if (s->state != ModelState::ready || !s->handle || !s->handle->engine) continue;
        const int clamped = std::min(max_batch, std::max(1, s->handle->engine->max_batch()));
        if (!s->handle->engine->set_max_batch_limit(clamped)) {
            for (std::size_t j = 0; j < i; ++j) {
                const auto& prev_s = catalog_[j];
                if (prev_s->state != ModelState::ready || !prev_s->handle ||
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
            slot->state = ModelState::unloaded;
        }
        if (slot) {
            std::unique_lock slk(slot->mu);
            slot->drain_cv.wait(slk, [&] { return slot->read_refs == 0; });
        }
        if (h) {
            std::shared_ptr<Scheduler> sc = h->scheduler;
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

            while (parked_total_bytes_.load(std::memory_order_acquire) > 0 &&
                   current_mem_avail_bytes() < opts_.ram_floor_bytes) {
                {
                    std::lock_guard check_lk(watchdog_mu_);
                    if (stop_watchdog_) break;
                }
                ScopedOpGuard op_guard(*this, true);
                if (!op_guard) break;

                std::shared_ptr<ModelSlot> oldest;
                std::shared_ptr<ModelHandle> evicted_handle;
                std::size_t pb = 0;
                {
                    std::lock_guard lk(router_mu_);
                    for (const auto& s : catalog_) {
                        if (s->state != ModelState::parked) continue;
                        if (!oldest || s->last_used_tick < oldest->last_used_tick) oldest = s;
                    }
                    if (oldest) {
                        pb = oldest->parked_bytes;
                        evicted_handle = std::move(oldest->handle);
                        oldest->state = ModelState::draining;
                    }
                }
                if (!oldest) break;
                destroy_handle_outside_lock(evicted_handle);
                {
                    std::lock_guard lk(router_mu_);
                    ram_park_reserved_bytes_ =
                        ram_park_reserved_bytes_ >= pb ? (ram_park_reserved_bytes_ - pb) : 0;
                    const std::size_t cur = parked_total_bytes_.load(std::memory_order_acquire);
                    parked_total_bytes_.fetch_sub(std::min(cur, pb), std::memory_order_acq_rel);
                    oldest->parked_bytes = 0;
                    oldest->state = ModelState::unloaded;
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

#include "mem/admission.h"

#include "core/checked.h"
#include "seppia/mem.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace seppia::mem {

Shortfall Account::check(std::size_t physical_bytes, std::size_t ownership_bytes) const {
    const auto available = checked::add(free_bytes, returned_bytes);
    const auto required = checked::add(checked::add(floor_bytes, charged_bytes),
                                       checked::add(pending_bytes, physical_bytes));
    const auto effective_owned = std::max(owned_bytes, observed_used_bytes);
    const auto owned =
        checked::add(checked::add(effective_owned, pending_owned_bytes), ownership_bytes);
    return {
        required > available ? required - available : 0,
        cap_bytes && owned > *cap_bytes ? owned - *cap_bytes : 0,
    };
}

std::size_t Account::headroom_bytes(std::size_t extra_floor_bytes) const noexcept {
    const std::size_t available = sat_add(free_bytes, returned_bytes);
    const std::size_t effective_floor = std::max(floor_bytes, extra_floor_bytes);
    const std::size_t committed =
        sat_add(effective_floor, sat_add(charged_bytes, pending_bytes));
    const std::size_t physical = sat_sub(available, committed);
    if (!cap_bytes) return physical;
    const std::size_t owned =
        sat_add(std::max(owned_bytes, observed_used_bytes), pending_owned_bytes);
    return std::min(physical, sat_sub(*cap_bytes, owned));
}

struct LedgerState {
    struct ResourceGate {
        std::thread::id exclusive_owner{};
        std::size_t exclusive_depth = 0;
        std::vector<std::thread::id> shared_owners;
    };

    std::mutex mu_;
    std::condition_variable cv_;
    Balance state_;
    bool retired_ = false;
    Ledger::ProbeDeviceFn probe_device_ = nullptr;
    std::vector<Ceiling> defaults_;
    std::vector<CeilingScope*> ceiling_scopes_;
    std::vector<ResourceGate> gates_;
    std::thread::id all_exclusive_owner_{};
    std::size_t all_exclusive_depth_ = 0;

    void check_healthy() const;
    void poison() noexcept;
    void sync_ceilings() noexcept;
    bool can_acquire_shared(std::span<const std::size_t> indices,
                            std::thread::id self) const noexcept;
    bool can_acquire_exclusive(std::span<const std::size_t> indices, bool all_scopes,
                               std::thread::id self) const noexcept;
};

namespace {

void require(const Limit& limit, std::size_t extra, std::size_t floor_override = 0) {
    if (!limit.is_resolved) throw std::runtime_error("required memory observation unavailable");
    Account effective = limit.account;
    effective.floor_bytes = std::max(effective.floor_bytes, floor_override);
    const auto gap = effective.check(extra, extra);
    const auto shortfall = std::max(gap.physical_shortfall_bytes, gap.ownership_shortfall_bytes);
    if (shortfall) {
        const bool is_ownership = gap.ownership_shortfall_bytes > gap.physical_shortfall_bytes;
        const auto base_owned = std::max(effective.owned_bytes, effective.observed_used_bytes);
        const auto demand = checked::add(base_owned, effective.pending_owned_bytes);
        const std::string detail =
            "memory admission denied (kind=" +
            std::to_string(static_cast<int>(limit.resource.kind)) +
            " id=" + std::to_string(limit.resource.id) +
            " free=" + std::to_string(effective.free_bytes) +
            " floor=" + std::to_string(effective.floor_bytes) +
            " owned=" + std::to_string(base_owned) +
            " shortfall=" + std::to_string(shortfall) + ")";
        throw Exhausted(limit.resource, detail.c_str(), shortfall, checked::add(demand, extra),
                        is_ownership);
    }
}

void verify_indices_locked(const LedgerState& state, std::span<const std::size_t> indices,
                           bool all_scopes) {
    state.check_healthy();
    if (all_scopes) {
        for (const auto& limit : state.state_.limits) require(limit, 0);
        return;
    }
    for (const auto idx : indices) require(state.state_.limits[idx], 0);
}

void cancel_pending(Account& account, std::size_t bytes) noexcept {
    account.pending_bytes -= bytes;
    account.pending_owned_bytes -= bytes;
}

bool gate_free_for_exclusive(const LedgerState::ResourceGate& gate,
                             std::thread::id self) noexcept {
    if (gate.exclusive_owner != std::thread::id{} && gate.exclusive_owner != self) return false;
    for (const auto owner : gate.shared_owners) {
        if (owner != self) return false;
    }
    return true;
}

}  // namespace

ScopeLock::ScopeLock(std::shared_ptr<LedgerState> owner, std::vector<std::size_t> indices,
                     bool exclusive, bool all_scopes)
    : owner_(std::move(owner)),
      indices_(std::move(indices)),
      exclusive_(exclusive),
      all_scopes_(all_scopes) {
    if (!owner_) return;
    const auto self = std::this_thread::get_id();
    std::unique_lock lock(owner_->mu_);
    if (exclusive_) {
        const auto holds_shared = [&](const LedgerState::ResourceGate& gate) noexcept {
            return std::ranges::find(gate.shared_owners, self) != gate.shared_owners.end();
        };
        const bool upgrading =
            all_scopes_ ? std::ranges::any_of(owner_->gates_, holds_shared)
                        : std::ranges::any_of(indices_, [&](std::size_t idx) noexcept {
                              return holds_shared(owner_->gates_[idx]);
                          });
        if (upgrading) {
            throw std::logic_error("cannot upgrade shared ledger gate");
        }
        owner_->cv_.wait(lock, [&] {
            return owner_->can_acquire_exclusive(indices_, all_scopes_, self);
        });
        if (all_scopes_) {
            owner_->all_exclusive_owner_ = self;
            ++owner_->all_exclusive_depth_;
        } else {
            for (const auto idx : indices_) {
                auto& gate = owner_->gates_[idx];
                gate.exclusive_owner = self;
                ++gate.exclusive_depth;
            }
        }
    } else {
        owner_->cv_.wait(lock, [&] { return owner_->can_acquire_shared(indices_, self); });
        for (const auto idx : indices_) {
            auto& owners = owner_->gates_[idx].shared_owners;
            if (owners.capacity() < owners.size() + 1u) {
                owners.reserve(std::max<std::size_t>(8u, owners.size() * 2u));
            }
        }
        for (const auto idx : indices_) {
            owner_->gates_[idx].shared_owners.push_back(self);
        }
    }
}

ScopeLock::~ScopeLock() noexcept { unlock(); }

ScopeLock::ScopeLock(ScopeLock&& other) noexcept
    : owner_(std::move(other.owner_)),
      indices_(std::move(other.indices_)),
      exclusive_(std::exchange(other.exclusive_, false)),
      all_scopes_(std::exchange(other.all_scopes_, false)) {}

ScopeLock& ScopeLock::operator=(ScopeLock&& other) noexcept {
    if (this != &other) {
        unlock();
        owner_ = std::move(other.owner_);
        indices_ = std::move(other.indices_);
        exclusive_ = std::exchange(other.exclusive_, false);
        all_scopes_ = std::exchange(other.all_scopes_, false);
    }
    return *this;
}

void ScopeLock::unlock() noexcept {
    if (!owner_) return;
    const auto self = std::this_thread::get_id();
    {
        std::lock_guard lock(owner_->mu_);
        if (all_scopes_) {
            if (--owner_->all_exclusive_depth_ == 0) owner_->all_exclusive_owner_ = {};
        } else if (exclusive_) {
            for (const auto idx : indices_) {
                auto& gate = owner_->gates_[idx];
                if (--gate.exclusive_depth == 0) gate.exclusive_owner = {};
            }
        } else {
            for (const auto idx : indices_) {
                auto& owners = owner_->gates_[idx].shared_owners;
                const auto it = std::ranges::find(owners, self);
                if (it != owners.end()) owners.erase(it);
            }
        }
    }
    owner_->cv_.notify_all();
    owner_.reset();
}

void ScopeLock::verify() const {
    if (!owner_) return;
    std::lock_guard lock(owner_->mu_);
    verify_indices_locked(*owner_, indices_, all_scopes_);
}

void ScopeLock::poison() noexcept {
    if (owner_) owner_->poison();
}

std::vector<ScopeLock::SampleTarget> ScopeLock::collect_targets(
    const std::shared_ptr<LedgerState>& state, std::span<const std::size_t> indices,
    bool all_scopes) {
    std::vector<SampleTarget> targets;
    std::lock_guard lock(state->mu_);
    const auto& limits = state->state_.limits;
    if (all_scopes) {
        targets.reserve(limits.size());
        for (std::size_t i = 0; i < limits.size(); ++i) {
            Limit copy = limits[i];
            copy.account.floor_bytes = state->defaults_[i].floor_bytes;
            copy.account.cap_bytes = limits[i].account.cap_bytes;
            targets.push_back(SampleTarget{i, copy});
        }
    } else {
        targets.reserve(indices.size());
        for (const auto idx : indices) {
            Limit copy = limits[idx];
            copy.account.floor_bytes = state->defaults_[idx].floor_bytes;
            copy.account.cap_bytes = limits[idx].account.cap_bytes;
            targets.push_back(SampleTarget{idx, copy});
        }
    }
    return targets;
}

void ScopeLock::commit_samples(const std::shared_ptr<LedgerState>& state,
                               std::span<const SampleValue> samples, bool invalidate_pending) {
    std::lock_guard lock(state->mu_);
    if (invalidate_pending) state->state_.epoch = checked::add(state->state_.epoch, 1);
    for (const auto& s : samples) {
        auto& limit = state->state_.limits[s.index];
        limit.is_resolved = s.reading.has_value();
        if (!s.reading) continue;
        limit.account.free_bytes = s.reading->free_bytes;
        limit.account.observed_used_bytes =
            s.reading->accounted_used_bytes.value_or(s.reading->used_bytes);
        if (s.reading->cap_bytes) state->defaults_[s.index].cap_bytes = s.reading->cap_bytes;
        limit.account.charged_bytes = 0;
        limit.account.returned_bytes = 0;
    }
    state->sync_ceilings();
}

bool valid(Resource resource) noexcept {
    return resource.id >= 0 && resource.kind <= ResourceKind::graph_keys;
}

bool covers_sources(std::span<const Limit> limits, const Limit& scope,
                    std::size_t direct_return) noexcept {
    auto owned = scope.account.owned_bytes;
    auto pending = scope.account.pending_bytes;
    auto reserved = scope.account.pending_owned_bytes;
    if (direct_return > owned) return false;
    owned -= direct_return;
    for (const auto& source : limits) {
        if (source.resource == scope.resource || !applies(source, scope.resource)) {
            continue;
        }
        const auto& device = source.account;
        if (device.owned_bytes > owned || device.pending_bytes > pending ||
            device.pending_owned_bytes > reserved) {
            return false;
        }
        owned -= device.owned_bytes;
        pending -= device.pending_bytes;
        reserved -= device.pending_owned_bytes;
    }
    return true;
}

std::optional<Resource> invalid_limit(std::span<const Limit> limits) noexcept {
    for (auto it = limits.begin(); it != limits.end(); ++it) {
        const auto id = it->resource;
        if (!valid(id) || std::ranges::find(limits, id, &Limit::resource) != it ||
            (it->is_unified_memory && id.kind != ResourceKind::device) ||
            !covers_sources(limits, *it, 0)) {
            return id;
        }
    }
    return {};
}

bool LedgerState::can_acquire_shared(std::span<const std::size_t> indices,
                                     std::thread::id self) const noexcept {
    if (all_exclusive_owner_ != std::thread::id{} && all_exclusive_owner_ != self) return false;
    for (const auto idx : indices) {
        const auto owner = gates_[idx].exclusive_owner;
        if (owner != std::thread::id{} && owner != self) return false;
    }
    return true;
}

bool LedgerState::can_acquire_exclusive(std::span<const std::size_t> indices, bool all_scopes,
                                        std::thread::id self) const noexcept {
    if (all_exclusive_owner_ != std::thread::id{} && all_exclusive_owner_ != self) return false;
    if (all_scopes) {
        for (const auto& gate : gates_) {
            if (!gate_free_for_exclusive(gate, self)) return false;
        }
        return true;
    }
    for (const auto idx : indices) {
        if (!gate_free_for_exclusive(gates_[idx], self)) return false;
    }
    return true;
}

void LedgerState::check_healthy() const {
    if (retired_) throw std::logic_error("closed memory ledger");
    if (!state_.healthy) throw std::runtime_error("memory backing lost during cleanup");
}

void LedgerState::poison() noexcept {
    std::lock_guard lock(mu_);
    state_.healthy = false;
}

void LedgerState::sync_ceilings() noexcept {
    for (std::size_t i = 0; i < state_.limits.size(); ++i) {
        auto& current = state_.limits[i];
        auto& account = current.account;
        account.floor_bytes = defaults_[i].floor_bytes;
        account.cap_bytes = defaults_[i].cap_bytes;
        for (const CeilingScope* scope : ceiling_scopes_) {
            for (const auto& ceiling : scope->ceilings_) {
                if (ceiling.resource != current.resource) continue;
                account.floor_bytes = std::max(account.floor_bytes, ceiling.floor_bytes);
                if (ceiling.cap_bytes &&
                    (!account.cap_bytes || *ceiling.cap_bytes < *account.cap_bytes)) {
                    account.cap_bytes = ceiling.cap_bytes;
                }
            }
        }
    }
}

CeilingScope::CeilingScope(Ledger& ledger, std::vector<Ceiling> ceilings)
    : ledger_(ledger.shared_), ceilings_(std::move(ceilings)) {
    for (const auto& limit : ceilings_) ledger.include(limit.resource);
    std::lock_guard lock(ledger_->mu_);
    ledger_->check_healthy();
    ledger_->ceiling_scopes_.push_back(this);
    ledger_->sync_ceilings();
}

CeilingScope::~CeilingScope() noexcept {
    std::lock_guard lock(ledger_->mu_);
    std::erase(ledger_->ceiling_scopes_, this);
    ledger_->sync_ceilings();
}

Ledger::~Ledger() noexcept {
    std::lock_guard lock(shared_->mu_);
    shared_->retired_ = true;
}

Ledger::Ledger(std::vector<Limit> limits, ProbeDeviceFn probe_device)
    : shared_(std::make_shared<LedgerState>()) {
    shared_->state_.limits = std::move(limits);
    shared_->probe_device_ = probe_device;
    if (shared_->state_.limits.empty() || invalid_limit(shared_->state_.limits)) {
        throw std::invalid_argument("invalid memory limits");
    }
    if (std::ranges::any_of(shared_->state_.limits, &Limit::is_unified_memory) &&
        std::ranges::find(shared_->state_.limits, Resource{ResourceKind::ram}, &Limit::resource) ==
            shared_->state_.limits.end()) {
        throw std::invalid_argument("missing shared memory resource");
    }
    shared_->defaults_.reserve(shared_->state_.limits.size());
    shared_->gates_.resize(shared_->state_.limits.size());
    for (const auto& limit : shared_->state_.limits) {
        shared_->defaults_.push_back(
            {limit.resource, limit.account.floor_bytes, limit.account.cap_bytes});
    }
}

void Ledger::include(Resource resource) {
    ProbeDeviceFn probe_device = nullptr;
    {
        std::lock_guard lock(shared_->mu_);
        if (std::ranges::find(shared_->state_.limits, resource, &Limit::resource) !=
            shared_->state_.limits.end()) {
            return;
        }
        if (shared_->probe_device_ == nullptr || !valid(resource)) {
            throw std::invalid_argument("unknown memory resource");
        }
        probe_device = shared_->probe_device_;
    }
    const auto fresh = probe_device(resource);
    if (fresh.resource != resource || resource.kind != ResourceKind::device ||
        fresh.account.owned_bytes || fresh.account.pending_bytes ||
        fresh.account.pending_owned_bytes) {
        throw std::invalid_argument("invalid new device limit");
    }
    std::lock_guard lock(shared_->mu_);
    auto& limits = shared_->state_.limits;
    if (std::ranges::find(limits, resource, &Limit::resource) != limits.end()) return;
    if (fresh.is_unified_memory &&
        std::ranges::find(limits, Resource{ResourceKind::ram}, &Limit::resource) == limits.end()) {
        throw std::invalid_argument("invalid new device limit");
    }
    const auto size = checked::add(limits.size(), 1);
    limits.reserve(size);
    shared_->defaults_.reserve(size);
    shared_->gates_.reserve(size);
    limits.push_back(fresh);
    shared_->defaults_.push_back(
        {resource, fresh.account.floor_bytes, fresh.account.cap_bytes});
    shared_->gates_.emplace_back();
    shared_->sync_ceilings();
}

std::optional<Limit> Ledger::probe(Resource resource) const noexcept {
    std::lock_guard lock(shared_->mu_);
    const auto& limits = shared_->state_.limits;
    const auto found = std::ranges::find(limits, resource, &Limit::resource);
    if (found == limits.end()) return {};
    return *found;
}

Balance Ledger::snapshot() const {
    std::lock_guard lock(shared_->mu_);
    return shared_->state_;
}

void Ledger::fail_cleanup(const std::shared_ptr<State>& state, const char* operation) noexcept {
    if (state) state->poison();
    std::fprintf(stderr, "memory teardown failed: %s\n", operation);
}

void Ledger::fail_cleanup(const char* operation) noexcept { fail_cleanup(shared_, operation); }

std::vector<std::size_t> Ledger::resolve_indices(const std::shared_ptr<State>& state,
                                                 std::span<const Resource> resources) {
    std::vector<std::size_t> indices;
    if (resources.empty()) return indices;
    std::lock_guard lock(state->mu_);
    const auto& limits = state->state_.limits;
    indices.reserve(resources.size());
    for (const auto resource : resources) {
        const auto found = std::ranges::find(limits, resource, &Limit::resource);
        if (found == limits.end()) {
            throw std::invalid_argument("unknown memory observation resource");
        }
        const auto idx = static_cast<std::size_t>(found - limits.begin());
        if (std::ranges::find(indices, idx) == indices.end()) indices.push_back(idx);
    }
    return indices;
}

std::vector<std::size_t> Ledger::resolve_affected_indices(const std::shared_ptr<State>& state,
                                                          Resource target, bool allow_missing) {
    std::lock_guard lock(state->mu_);
    const auto& limits = state->state_.limits;
    const auto source = std::ranges::find(limits, target, &Limit::resource);
    if (source == limits.end()) {
        if (allow_missing) return {};
        throw std::invalid_argument("unknown memory observation resource");
    }
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < limits.size(); ++i) {
        if (applies(*source, limits[i].resource)) indices.push_back(i);
    }
    return indices;
}

ScopeLock Ledger::lock_resources(std::span<const Resource> resources) {
    const bool all_scopes = resources.empty();
    std::vector<std::size_t> indices = resolve_indices(shared_, resources);
    return ScopeLock(shared_, std::move(indices), true, all_scopes);
}

ScopeLock Ledger::lock_scope(std::optional<Resource> target) {
    if (target) include(*target);
    const bool all_scopes = !target.has_value();
    std::vector<std::size_t> indices =
        target ? resolve_affected_indices(shared_, *target, false) : std::vector<std::size_t>{};
    return ScopeLock(shared_, std::move(indices), true, all_scopes);
}

ScopeLock Ledger::lock_scope(const std::shared_ptr<State>& state, std::optional<Resource> target) {
    if (!state) return {};
    bool all_scopes = !target.has_value();
    std::vector<std::size_t> indices;
    if (target) {
        indices = resolve_affected_indices(state, *target, true);
        if (indices.empty()) all_scopes = true;
    }
    return ScopeLock(state, std::move(indices), true, all_scopes);
}

void Ledger::verify(std::span<const Resource> resources) const {
    if (resources.empty()) {
        std::lock_guard lock(shared_->mu_);
        verify_indices_locked(*shared_, {}, true);
        return;
    }
    const auto indices = resolve_indices(shared_, resources);
    std::lock_guard lock(shared_->mu_);
    verify_indices_locked(*shared_, indices, false);
}

Reservation Ledger::reserve(std::span<const Amount> requests) {
    if (requests.empty()) throw std::invalid_argument("empty memory reservation");
    for (const auto& request : requests) include(request.resource);

    std::vector<Reservation::Debit> debits;
    std::vector<std::size_t> indices;
    {
        std::lock_guard lock(shared_->mu_);
        const auto& limits = shared_->state_.limits;
        for (const auto& request : requests) {
            const auto source = std::ranges::find(limits, request.resource, &Limit::resource);
            for (std::size_t i = 0; i < limits.size(); ++i) {
                if (!applies(*source, limits[i].resource)) continue;
                const auto debit = std::ranges::find_if(
                    debits, [i](const auto& entry) { return entry.index == i; });
                if (debit == debits.end()) {
                    debits.push_back({i, request.bytes, request.floor_bytes});
                    indices.push_back(i);
                } else {
                    debit->bytes = checked::add(debit->bytes, request.bytes);
                    debit->floor_bytes = std::max(debit->floor_bytes, request.floor_bytes);
                }
            }
        }
    }

    const ScopeLock lock(shared_, std::move(indices), false, false);
    std::lock_guard mu_lock(shared_->mu_);
    shared_->check_healthy();
    for (const auto& debit : debits) {
        require(shared_->state_.limits[debit.index], debit.bytes, debit.floor_bytes);
    }
    for (const auto& debit : debits) {
        auto& account = shared_->state_.limits[debit.index].account;
        account.pending_bytes += debit.bytes;
        account.pending_owned_bytes += debit.bytes;
    }
    Reservation res;
    res.debits_ = std::move(debits);
    res.epoch_ = shared_->state_.epoch;
    res.owner_ = shared_;
    return res;
}

Reservation::Reservation(Reservation&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      debits_(std::move(other.debits_)),
      epoch_(other.epoch_),
      committed_(other.committed_) {}

Reservation& Reservation::operator=(Reservation&& other) noexcept {
    if (this != &other) {
        withdraw();
        owner_ = std::exchange(other.owner_, nullptr);
        debits_ = std::move(other.debits_);
        epoch_ = other.epoch_;
        committed_ = other.committed_;
    }
    return *this;
}

Reservation::~Reservation() noexcept { withdraw(); }

void Reservation::withdraw() noexcept {
    if (!owner_) return;
    auto owner = owner_;
    std::lock_guard lock(owner->mu_);
    if (committed_) {
        owner->state_.healthy = false;
    } else {
        for (const auto& debit : debits_) {
            cancel_pending(owner->state_.limits[debit.index].account, debit.bytes);
        }
    }
    owner_ = nullptr;
}

ScopeLock Reservation::lock_for_commit() {
    if (!owner_ || committed_) throw std::logic_error("memory reservation is not pending");
    std::vector<std::size_t> indices;
    indices.reserve(debits_.size());
    for (const auto& debit : debits_) indices.push_back(debit.index);
    return ScopeLock(owner_, std::move(indices), false, false);
}

void Reservation::validate_commit() {
    auto& state = owner_->state_;
    std::lock_guard lock(owner_->mu_);
    owner_->check_healthy();
    if (state.epoch != epoch_) throw std::logic_error("stale memory reservation");
    for (const auto& debit : debits_) {
        require(state.limits[debit.index], 0, debit.floor_bytes);
        const auto& account = state.limits[debit.index].account;
        checked::add(account.charged_bytes, debit.bytes);
        checked::add(account.owned_bytes, debit.bytes);
        if (account.observed_used_bytes) checked::add(account.observed_used_bytes, debit.bytes);
    }
}

void Reservation::cancel_and_detach() noexcept {
    if (!owner_) return;
    auto owner = owner_;
    std::lock_guard lock(owner->mu_);
    for (const auto& debit : debits_) {
        cancel_pending(owner->state_.limits[debit.index].account, debit.bytes);
    }
    owner_ = nullptr;
}

void Reservation::poison_and_detach() noexcept {
    if (!owner_) return;
    owner_->poison();
    owner_ = nullptr;
}

void Reservation::finish_commit() noexcept {
    std::lock_guard lock(owner_->mu_);
    auto& state = owner_->state_;
    for (const auto& debit : debits_) {
        auto& account = state.limits[debit.index].account;
        cancel_pending(account, debit.bytes);
        account.charged_bytes += debit.bytes;
        account.owned_bytes += debit.bytes;
        if (account.observed_used_bytes) account.observed_used_bytes += debit.bytes;
    }
    committed_ = true;
}

ScopeLock Reservation::lock_for_release() {
    if (!owner_ || !committed_) throw std::logic_error("memory reservation is not committed");
    std::vector<std::size_t> indices;
    indices.reserve(debits_.size());
    for (const auto& debit : debits_) indices.push_back(debit.index);
    return ScopeLock(owner_, std::move(indices), false, false);
}

void Reservation::validate_release() {
    auto& limits = owner_->state_.limits;
    std::lock_guard lock(owner_->mu_);
    for (const auto& debit : debits_) {
        const auto& account = limits[debit.index].account;
        if (account.owned_bytes < debit.bytes) throw std::logic_error("memory ownership lost");
        checked::add(account.returned_bytes, debit.bytes);
    }
}

void Reservation::finish_release() noexcept {
    auto owner = owner_;
    std::lock_guard lock(owner->mu_);
    auto& limits = owner->state_.limits;
    for (const auto& debit : debits_) {
        auto& account = limits[debit.index].account;
        account.owned_bytes -= debit.bytes;
        account.returned_bytes += debit.bytes;
        if (account.observed_used_bytes) {
            account.observed_used_bytes = account.observed_used_bytes > debit.bytes
                                              ? account.observed_used_bytes - debit.bytes
                                              : 0;
        }
    }
    owner_ = nullptr;
}

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes) noexcept {
    const std::size_t raw_avail = sat_sub(mem.effective_available_bytes(), floor_bytes);
    if (ledger == nullptr) return raw_avail;

    constexpr std::array<Resource, 3> k_scopes{{
        Resource{ResourceKind::ram},
        Resource{ResourceKind::commit},
        Resource{ResourceKind::cgroup},
    }};
    std::size_t headroom = std::numeric_limits<std::size_t>::max();
    bool saw_scope = false;
    for (const Resource scope : k_scopes) {
        const auto probed = ledger->probe(scope);
        if (!probed) continue;
        saw_scope = true;
        if (!probed->is_resolved) return 0;
        headroom = std::min(headroom, probed->account.headroom_bytes(floor_bytes));
    }
    if (!saw_scope) return raw_avail;
    return mem.total_bytes > 0 ? std::min(headroom, raw_avail) : headroom;
}

Reading observe_device_reading(const DeviceObservationInput& in) noexcept {
    const DeviceCapacity obs = observe_device_capacity(DeviceCapacityInput{
        .cuda_free_bytes = in.cuda_free_bytes,
        .nvml_free_bytes = in.nvml_free_bytes.value_or(0),
        .has_nvml_free = in.nvml_free_bytes.has_value(),
        .total_bytes = in.total_bytes,
        .owned_bytes = in.owned_bytes,
        .nvml_process_usage_bytes = in.nvml_process_usage_bytes.value_or(0),
        .has_nvml_process_usage = in.nvml_process_usage_bytes.has_value(),
        .external_baseline_used_bytes = in.external_baseline_used_bytes.value_or(0),
        .has_external_baseline = in.external_baseline_used_bytes.has_value(),
        .graph_pool_reserved_bytes = in.graph_pool_reserved_bytes,
        .default_mempool_reserved_bytes = in.default_mempool_reserved_bytes,
        .is_wddm = in.is_wddm,
        .is_unified_memory = in.is_unified_memory,
        .host_total_ram_bytes = in.host_total_ram_bytes,
    });
    return Reading{
        .free_bytes = obs.free_bytes,
        .cap_bytes = obs.cap_bytes,
        .used_bytes = obs.used_bytes,
        .accounted_used_bytes = obs.accounted_used_bytes,
    };
}

}  // namespace seppia::mem

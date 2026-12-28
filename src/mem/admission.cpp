#include "mem/admission.h"

#include "core/checked.h"
#include "seppia/vram.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace seppia::admission {
inline namespace v084 {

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
    const std::size_t available = vram::sat_add(free_bytes, returned_bytes);
    const std::size_t effective_floor = std::max(floor_bytes, extra_floor_bytes);
    const std::size_t committed =
        vram::sat_add(effective_floor, vram::sat_add(charged_bytes, pending_bytes));
    const std::size_t physical = vram::sat_sub(available, committed);
    if (!cap_bytes) return physical;
    const std::size_t owned =
        vram::sat_add(std::max(owned_bytes, observed_used_bytes), pending_owned_bytes);
    return std::min(physical, vram::sat_sub(*cap_bytes, owned));
}

}  // namespace v084

struct Ledger::State {
    struct ResourceGate {
        std::thread::id exclusive_owner{};
        std::size_t exclusive_depth = 0;
        std::vector<std::thread::id> shared_owners;
    };

    std::mutex stats_;
    std::condition_variable gate_cv_;
    Balance state_;
    bool retired_ = false;
    DiscoverFn discover_ = nullptr;
    std::vector<Ceiling> defaults_;
    std::vector<Budget*> budgets_;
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

void verify_indices_locked(const Ledger::State& state, std::span<const std::size_t> indices,
                           bool all_scopes) {
    state.check_healthy();
    if (all_scopes) {
        for (const auto& limit : state.state_.limits) require(limit, 0);
        return;
    }
    for (const auto idx : indices) require(state.state_.limits[idx], 0);
}

void cancel(Account& account, std::size_t bytes) noexcept {
    account.pending_bytes -= bytes;
    account.pending_owned_bytes -= bytes;
}

bool gate_free_for_exclusive(const Ledger::State::ResourceGate& gate,
                             std::thread::id self) noexcept {
    if (gate.exclusive_owner != std::thread::id{} && gate.exclusive_owner != self) return false;
    for (const auto owner : gate.shared_owners) {
        if (owner != self) return false;
    }
    return true;
}

}  // namespace

Ledger::GateToken::GateToken(std::shared_ptr<State> owner, std::vector<std::size_t> indices,
                             bool exclusive, bool all_scopes)
    : owner_(std::move(owner)),
      indices_(std::move(indices)),
      exclusive_(exclusive),
      all_scopes_(all_scopes) {
    const auto self = std::this_thread::get_id();
    std::unique_lock lock(owner_->stats_);
    if (exclusive_) {
        const auto holds_shared = [&](const State::ResourceGate& gate) noexcept {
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
        owner_->gate_cv_.wait(lock, [&] {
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
        owner_->gate_cv_.wait(lock, [&] { return owner_->can_acquire_shared(indices_, self); });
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

Ledger::GateToken::~GateToken() noexcept { release(); }

Ledger::GateToken::GateToken(GateToken&& other) noexcept
    : owner_(std::move(other.owner_)),
      indices_(std::move(other.indices_)),
      exclusive_(std::exchange(other.exclusive_, false)),
      all_scopes_(std::exchange(other.all_scopes_, false)) {}

Ledger::GateToken& Ledger::GateToken::operator=(GateToken&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::move(other.owner_);
        indices_ = std::move(other.indices_);
        exclusive_ = std::exchange(other.exclusive_, false);
        all_scopes_ = std::exchange(other.all_scopes_, false);
    }
    return *this;
}

void Ledger::GateToken::release() noexcept {
    if (!owner_) return;
    const auto self = std::this_thread::get_id();
    {
        std::lock_guard lock(owner_->stats_);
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
    owner_->gate_cv_.notify_all();
    owner_.reset();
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
        if (source.resource == scope.resource || !admission::applies(source, scope.resource)) {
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

bool Ledger::State::can_acquire_shared(std::span<const std::size_t> indices,
                                       std::thread::id self) const noexcept {
    if (all_exclusive_owner_ != std::thread::id{} && all_exclusive_owner_ != self) return false;
    for (const auto idx : indices) {
        const auto owner = gates_[idx].exclusive_owner;
        if (owner != std::thread::id{} && owner != self) return false;
    }
    return true;
}

bool Ledger::State::can_acquire_exclusive(std::span<const std::size_t> indices, bool all_scopes,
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

Ledger::~Ledger() noexcept {
    std::lock_guard lock(shared_->stats_);
    shared_->retired_ = true;
}

Ledger::Ledger(std::vector<Limit> limits, DiscoverFn discover) : shared_(std::make_shared<State>()) {
    shared_->state_.limits = std::move(limits);
    shared_->discover_ = discover;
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
    DiscoverFn discover = nullptr;
    {
        std::lock_guard lock(shared_->stats_);
        if (std::ranges::find(shared_->state_.limits, resource, &Limit::resource) !=
            shared_->state_.limits.end()) {
            return;
        }
        if (shared_->discover_ == nullptr || !valid(resource)) {
            throw std::invalid_argument("unknown memory resource");
        }
        discover = shared_->discover_;
    }
    const auto fresh = discover(resource);
    if (fresh.resource != resource || resource.kind != ResourceKind::device ||
        fresh.account.owned_bytes || fresh.account.pending_bytes ||
        fresh.account.pending_owned_bytes) {
        throw std::invalid_argument("invalid new device limit");
    }
    std::lock_guard lock(shared_->stats_);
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

void Ledger::State::sync_ceilings() noexcept {
    for (std::size_t i = 0; i < state_.limits.size(); ++i) {
        auto& current = state_.limits[i];
        auto& account = current.account;
        account.floor_bytes = defaults_[i].floor_bytes;
        account.cap_bytes = defaults_[i].cap_bytes;
        for (const Budget* budget : budgets_) {
            for (const auto& ceiling : budget->ceilings_) {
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

Ledger::Budget::Budget(Ledger& ledger, std::vector<Ceiling> ceilings)
    : ledger_(ledger.shared_), ceilings_(std::move(ceilings)) {
    for (const auto& limit : ceilings_) ledger.include(limit.resource);
    std::lock_guard lock(ledger_->stats_);
    ledger_->check_healthy();
    ledger_->budgets_.push_back(this);
    ledger_->sync_ceilings();
}

Ledger::Budget::~Budget() noexcept {
    std::lock_guard lock(ledger_->stats_);
    std::erase(ledger_->budgets_, this);
    ledger_->sync_ceilings();
}

std::optional<Limit> Ledger::inspect(Resource resource) const noexcept {
    std::lock_guard lock(shared_->stats_);
    const auto& limits = shared_->state_.limits;
    const auto found = std::ranges::find(limits, resource, &Limit::resource);
    if (found == limits.end()) return {};
    return *found;
}

Balance Ledger::snapshot() const {
    std::lock_guard lock(shared_->stats_);
    return shared_->state_;
}

void Ledger::State::check_healthy() const {
    if (retired_) throw std::logic_error("closed memory ledger");
    if (!state_.healthy) throw std::runtime_error("memory backing lost during cleanup");
}

void Ledger::State::poison() noexcept {
    std::lock_guard lock(stats_);
    state_.healthy = false;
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
    std::lock_guard lock(state->stats_);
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
    std::lock_guard lock(state->stats_);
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

Ledger::GateToken Ledger::acquire_exclusive(const std::shared_ptr<State>& state,
                                            std::vector<std::size_t> indices, bool all_scopes) {
    return GateToken(state, std::move(indices), true, all_scopes);
}

std::vector<Ledger::SampleTarget> Ledger::collect_sample_targets(
    const std::shared_ptr<State>& state, std::span<const std::size_t> indices, bool all_scopes) {
    std::vector<SampleTarget> targets;
    std::lock_guard lock(state->stats_);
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

void Ledger::commit_sample_results(const std::shared_ptr<State>& state,
                                   std::span<const SampleResult> results,
                                   bool invalidate_pending) {
    std::lock_guard lock(state->stats_);
    if (invalidate_pending) state->state_.epoch = checked::add(state->state_.epoch, 1);
    for (const auto& r : results) {
        auto& limit = state->state_.limits[r.index];
        limit.is_resolved = r.reading.has_value();
        if (!r.reading) continue;
        limit.account.free_bytes = r.reading->free_bytes;
        limit.account.observed_used_bytes = r.reading->used_bytes;
        if (r.reading->cap_bytes) state->defaults_[r.index].cap_bytes = r.reading->cap_bytes;
        limit.account.charged_bytes = 0;
        limit.account.returned_bytes = 0;
    }
    state->sync_ceilings();
}

void Ledger::verify_scope(const std::shared_ptr<State>& state,
                          std::span<const std::size_t> indices, bool all_scopes) {
    std::lock_guard lock(state->stats_);
    verify_indices_locked(*state, indices, all_scopes);
}

void Ledger::poison_state(const std::shared_ptr<State>& state) noexcept {
    if (state) state->poison();
}

void Ledger::verify(std::span<const Resource> resources) const {
    if (resources.empty()) {
        verify_scope(shared_, {}, true);
        return;
    }
    const auto indices = resolve_indices(shared_, resources);
    verify_scope(shared_, indices, false);
}

Ledger::Grant Ledger::reserve(std::span<const Amount> requests) {
    if (requests.empty()) throw std::invalid_argument("empty memory reservation");
    for (const auto& request : requests) include(request.resource);

    std::vector<Grant::Debit> debits;
    std::vector<std::size_t> indices;
    {
        std::lock_guard lock(shared_->stats_);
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

    const GateToken guard(shared_, std::move(indices), false, false);
    std::lock_guard lock(shared_->stats_);
    shared_->check_healthy();
    for (const auto& debit : debits) {
        require(shared_->state_.limits[debit.index], debit.bytes, debit.floor_bytes);
    }
    for (const auto& debit : debits) {
        auto& account = shared_->state_.limits[debit.index].account;
        account.pending_bytes += debit.bytes;
        account.pending_owned_bytes += debit.bytes;
    }
    Grant grant;
    grant.debits_ = std::move(debits);
    grant.epoch_ = shared_->state_.epoch;
    grant.owner_ = shared_;
    return grant;
}

Ledger::Grant::Grant(Grant&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      debits_(std::move(other.debits_)),
      epoch_(other.epoch_),
      backed_(other.backed_) {}

Ledger::Grant& Ledger::Grant::operator=(Grant&& other) noexcept {
    if (this != &other) {
        withdraw();
        owner_ = std::exchange(other.owner_, nullptr);
        debits_ = std::move(other.debits_);
        epoch_ = other.epoch_;
        backed_ = other.backed_;
    }
    return *this;
}

Ledger::Grant::~Grant() noexcept { withdraw(); }

void Ledger::Grant::withdraw() noexcept {
    if (!owner_) return;
    auto owner = owner_;
    std::lock_guard lock(owner->stats_);
    if (backed_) {
        owner->state_.healthy = false;
    } else {
        for (const auto& debit : debits_) {
            cancel(owner->state_.limits[debit.index].account, debit.bytes);
        }
    }
    owner_ = nullptr;
}

Ledger::GateToken Ledger::Grant::start_back() {
    if (!owner_ || backed_) throw std::logic_error("memory grant is not pending");
    std::vector<std::size_t> indices;
    indices.reserve(debits_.size());
    for (const auto& debit : debits_) indices.push_back(debit.index);
    return GateToken(owner_, std::move(indices), false, false);
}

void Ledger::Grant::validate_back_locked() {
    auto& state = owner_->state_;
    std::lock_guard lock(owner_->stats_);
    owner_->check_healthy();
    if (state.epoch != epoch_) throw std::logic_error("stale memory grant");
    for (const auto& debit : debits_) {
        require(state.limits[debit.index], 0, debit.floor_bytes);
        const auto& account = state.limits[debit.index].account;
        checked::add(account.charged_bytes, debit.bytes);
        checked::add(account.owned_bytes, debit.bytes);
        if (account.observed_used_bytes) checked::add(account.observed_used_bytes, debit.bytes);
    }
}

void Ledger::Grant::cancel_and_detach() noexcept {
    if (!owner_) return;
    auto owner = owner_;
    std::lock_guard lock(owner->stats_);
    for (const auto& debit : debits_) {
        cancel(owner->state_.limits[debit.index].account, debit.bytes);
    }
    owner_ = nullptr;
}

void Ledger::Grant::poison_and_detach() noexcept {
    if (!owner_) return;
    owner_->poison();
    owner_ = nullptr;
}

void Ledger::Grant::commit_back_locked() noexcept {
    std::lock_guard lock(owner_->stats_);
    auto& state = owner_->state_;
    for (const auto& debit : debits_) {
        auto& account = state.limits[debit.index].account;
        cancel(account, debit.bytes);
        account.charged_bytes += debit.bytes;
        account.owned_bytes += debit.bytes;
        if (account.observed_used_bytes) account.observed_used_bytes += debit.bytes;
    }
    backed_ = true;
}

Ledger::GateToken Ledger::Grant::start_release() {
    if (!owner_ || !backed_) throw std::logic_error("memory grant is not backed");
    std::vector<std::size_t> indices;
    indices.reserve(debits_.size());
    for (const auto& debit : debits_) indices.push_back(debit.index);
    return GateToken(owner_, std::move(indices), false, false);
}

void Ledger::Grant::validate_release_locked() {
    auto& limits = owner_->state_.limits;
    std::lock_guard lock(owner_->stats_);
    for (const auto& debit : debits_) {
        const auto& account = limits[debit.index].account;
        if (account.owned_bytes < debit.bytes) throw std::logic_error("memory ownership lost");
        checked::add(account.returned_bytes, debit.bytes);
    }
}

void Ledger::Grant::commit_release_locked() noexcept {
    auto owner = owner_;
    std::lock_guard lock(owner->stats_);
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
    const std::size_t raw_avail = vram::sat_sub(mem.effective_available_bytes(), floor_bytes);
    if (ledger == nullptr) return raw_avail;

    constexpr std::array<Resource, 3> k_scopes{{
        Resource{ResourceKind::ram},
        Resource{ResourceKind::commit},
        Resource{ResourceKind::cgroup},
    }};
    std::size_t headroom = std::numeric_limits<std::size_t>::max();
    bool saw_scope = false;
    for (const Resource scope : k_scopes) {
        const auto inspected = ledger->inspect(scope);
        if (!inspected) continue;
        saw_scope = true;
        if (!inspected->is_resolved) return 0;
        headroom = std::min(headroom, inspected->account.headroom_bytes(floor_bytes));
    }
    if (!saw_scope) return raw_avail;
    return mem.total_bytes > 0 ? std::min(headroom, raw_avail) : headroom;
}

}  // namespace seppia::admission

namespace seppia::cuda {

admission::Reading observe_device_reading(const DeviceObservationInput& in) noexcept {
    const std::size_t pool_reserved =
        vram::sat_add(in.graph_pool_reserved_bytes, in.default_mempool_reserved_bytes);
    const std::size_t owned_plus_pools = vram::sat_add(in.owned_bytes, pool_reserved);
    const std::size_t device_used = vram::sat_sub(in.total_bytes, in.reported_free_bytes);
    const std::size_t fallback_used =
        (!in.is_unified_memory && in.external_baseline_used_bytes.has_value())
            ? vram::sat_sub(device_used, *in.external_baseline_used_bytes)
            : owned_plus_pools;
    const std::size_t observed_used =
        in.nvml_process_usage_bytes.has_value()
            ? std::max(*in.nvml_process_usage_bytes, owned_plus_pools)
            : std::max(fallback_used, owned_plus_pools);
    const std::size_t cap = (in.is_unified_memory && in.host_total_ram_bytes > 0)
                                ? std::min(in.total_bytes, in.host_total_ram_bytes)
                                : in.total_bytes;
    const std::size_t remaining = vram::sat_sub(cap, std::max(in.owned_bytes, observed_used));
    return admission::Reading{
        .free_bytes = std::min(in.reported_free_bytes, remaining),
        .cap_bytes = cap,
        .used_bytes = observed_used,
    };
}

}  // namespace seppia::cuda

#include "core/admission.h"

#include "core/checked.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <utility>

namespace seppia::admission {
inline namespace v084 {

Shortfall Account::check(std::size_t physical_bytes, std::size_t ownership_bytes) const {
    const auto available = checked::add(free_bytes, returned_bytes);
    const auto required = checked::add(checked::add(floor_bytes, charged_bytes),
                                       checked::add(pending_bytes, physical_bytes));
    const auto owned = checked::add(checked::add(owned_bytes, pending_owned_bytes), ownership_bytes);
    return {
        required > available ? required - available : 0,
        cap_bytes && owned > *cap_bytes ? owned - *cap_bytes : 0,
    };
}

}  // namespace v084
namespace {

void require(const Limit& limit, std::size_t extra) {
    if (!limit.is_resolved) throw std::runtime_error("required memory observation unavailable");
    const auto gap = limit.account.check(extra, extra);
    const auto shortfall = std::max(gap.physical_shortfall_bytes, gap.ownership_shortfall_bytes);
    if (shortfall) {
        const auto demand = checked::add(limit.account.owned_bytes, limit.account.pending_owned_bytes);
        throw Exhausted(limit.resource, "memory admission denied", shortfall, checked::add(demand, extra));
    }
}

void cancel(Account& account, std::size_t bytes) noexcept {
    account.pending_bytes -= bytes;
    account.pending_owned_bytes -= bytes;
}

}  // namespace

bool valid(Resource resource) noexcept {
    return resource.id >= 0 && resource.kind <= ResourceKind::graph_keys;
}

bool covers_sources(std::span<const Limit> limits, const Limit& scope, std::size_t direct_return) noexcept {
    auto owned = scope.account.owned_bytes;
    auto pending = scope.account.pending_bytes;
    auto reserved = scope.account.pending_owned_bytes;
    if (direct_return > owned) return false;
    owned -= direct_return;
    for (const auto& source : limits) {
        if (source.resource == scope.resource || !admission::applies(source, scope.resource)) continue;
        const auto& device = source.account;
        if (device.owned_bytes > owned || device.pending_bytes > pending ||
            device.pending_owned_bytes > reserved) return false;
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
            !covers_sources(limits, *it, 0)) return id;
    }
    return {};
}

Ledger::Ledger(std::vector<Limit> limits, Discover discover)
    : state_{std::move(limits)}, discover_(std::move(discover)) {
    if (state_.limits.empty() || invalid_limit(state_.limits)) {
        throw std::invalid_argument("invalid memory limits");
    }
    if (std::ranges::any_of(state_.limits, &Limit::is_unified_memory) &&
        std::ranges::find(state_.limits, Resource{ResourceKind::ram}, &Limit::resource) ==
            state_.limits.end()) {
        throw std::invalid_argument("missing shared memory resource");
    }
    for (const auto& limit : state_.limits) {
        defaults_.push_back({limit.resource, limit.account.floor_bytes, limit.account.cap_bytes});
    }
}

void Ledger::include(Resource resource) {
    auto& limits = state_.limits;
    if (std::ranges::find(limits, resource, &Limit::resource) != limits.end()) return;
    if (!discover_ || !valid(resource)) throw std::invalid_argument("unknown memory resource");
    const auto fresh = discover_(resource);
    if (fresh.resource != resource || resource.kind != ResourceKind::device ||
        fresh.account.owned_bytes || fresh.account.pending_bytes || fresh.account.pending_owned_bytes ||
        (fresh.is_unified_memory && std::ranges::find(limits, Resource{ResourceKind::ram},
                                                      &Limit::resource) == limits.end())) {
        throw std::invalid_argument("invalid new device limit");
    }
    std::lock_guard lock(stats_);
    const auto size = checked::add(limits.size(), 1);
    limits.reserve(size);
    defaults_.reserve(size);
    limits.push_back(fresh);
    defaults_.push_back({resource, fresh.account.floor_bytes, fresh.account.cap_bytes});
}

void Ledger::update_ceilings() noexcept {
    for (std::size_t i = 0; i < state_.limits.size(); ++i) {
        auto& current = state_.limits[i];
        auto& account = current.account;
        account.floor_bytes = defaults_[i].floor_bytes;
        account.cap_bytes = defaults_[i].cap_bytes;
        for (const Budget* budget : budgets_) {
            for (const auto& ceiling : budget->ceilings_) {
                if (ceiling.resource != current.resource) continue;
                account.floor_bytes = std::max(account.floor_bytes, ceiling.floor_bytes);
                if (ceiling.cap_bytes && (!account.cap_bytes || *ceiling.cap_bytes < *account.cap_bytes)) {
                    account.cap_bytes = ceiling.cap_bytes;
                }
            }
        }
    }
}

Ledger::Budget::Budget(Ledger& ledger, std::vector<Ceiling> ceilings)
    : ledger_(ledger), ceilings_(std::move(ceilings)) {
    std::lock_guard change(ledger_.transitions_);
    for (const auto& limit : ceilings_) ledger_.include(limit.resource);
    std::lock_guard lock(ledger_.stats_);
    ledger_.check_healthy();
    ledger_.budgets_.push_back(this);
    ledger_.update_ceilings();
}

Ledger::Budget::~Budget() noexcept {
    std::lock_guard change(ledger_.transitions_);
    std::lock_guard lock(ledger_.stats_);
    std::erase(ledger_.budgets_, this);
    ledger_.update_ceilings();
}

Balance Ledger::snapshot() const {
    std::lock_guard lock(stats_);
    return state_;
}

void Ledger::check_healthy() const {
    if (!state_.healthy) throw std::runtime_error("memory backing lost during cleanup");
}

void Ledger::poison() noexcept {
    std::lock_guard lock(stats_);
    state_.healthy = false;
}

void Ledger::verify() const {
    std::lock_guard lock(stats_);
    check_healthy();
    for (const auto& limit : state_.limits) require(limit, 0);
}

void Ledger::sample(const Probe& observe, bool invalidate_pending) {
    auto next = snapshot();
    for (auto& limit : next.limits) {
        const auto reading = observe(limit);
        limit.is_resolved = reading.has_value();
        if (!reading) continue;
        auto& account = limit.account;
        account.free_bytes = reading->free_bytes;
        account.floor_bytes = reading->floor_bytes;
        account.charged_bytes = 0;
        account.returned_bytes = 0;
    }
    std::lock_guard lock(stats_);
    if (invalidate_pending) state_.epoch = checked::add(state_.epoch, 1);
    state_.limits.swap(next.limits);
    for (std::size_t i = 0; i < state_.limits.size(); ++i) {
        const auto& current = state_.limits[i];
        if (current.is_resolved) defaults_[i].floor_bytes = current.account.floor_bytes;
    }
    update_ceilings();
}

void Ledger::refresh(const Probe& observe, bool invalidate_pending) {
    std::lock_guard change(transitions_);
    sample(observe, invalidate_pending);
}

void Ledger::opaque(const Action& fence, const Probe& observe, const Action& operation) {
    std::lock_guard change(transitions_);
    const auto boundary = [&] {
        try {
            fence();
            sample(observe);
        } catch (...) {
            poison();
            throw;
        }
    };
    boundary();
    verify();
    std::exception_ptr error;
    try {
        operation();
    } catch (...) {
        error = std::current_exception();
    }
    boundary();
    if (error) {
        try {
            std::rethrow_exception(error);
        } catch (const Exhausted&) {
            verify();
            throw;
        }
    }
    verify();
}

Ledger::Grant Ledger::reserve(std::span<const Amount> requests) {
    if (requests.empty()) throw std::invalid_argument("empty memory reservation");
    std::lock_guard change(transitions_);
    for (const auto& request : requests) include(request.resource);
    std::lock_guard lock(stats_);
    check_healthy();
    Grant grant;
    for (const auto& request : requests) {
        const auto source = std::ranges::find(state_.limits, request.resource, &Limit::resource);
        for (std::size_t i = 0; i < state_.limits.size(); ++i) {
            if (!applies(*source, state_.limits[i].resource)) continue;
            const auto debit = std::ranges::find_if(grant.debits_, [i](const auto& entry) {
                return entry.first == i;
            });
            if (debit == grant.debits_.end()) grant.debits_.emplace_back(i, request.bytes);
            else debit->second = checked::add(debit->second, request.bytes);
        }
    }
    for (const auto& [i, bytes] : grant.debits_) require(state_.limits[i], bytes);
    for (const auto& [i, bytes] : grant.debits_) {
        auto& account = state_.limits[i].account;
        account.pending_bytes += bytes;
        account.pending_owned_bytes += bytes;
    }
    grant.epoch_ = state_.epoch;
    grant.owner_ = this;
    return grant;
}

Ledger::Grant::Grant(Grant&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), debits_(std::move(other.debits_)),
      epoch_(other.epoch_), backed_(other.backed_) {}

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
    std::lock_guard change(owner_->transitions_);
    std::lock_guard lock(owner_->stats_);
    if (backed_) {
        owner_->state_.healthy = false;
    } else {
        for (const auto& [i, bytes] : debits_) cancel(owner_->state_.limits[i].account, bytes);
    }
    owner_ = nullptr;
}

void Ledger::Grant::back(const Action& acquire, const Action& undo) {
    if (!owner_ || backed_) throw std::logic_error("memory grant is not pending");
    std::lock_guard change(owner_->transitions_);
    auto& state = owner_->state_;
    bool started = false;
    try {
        {
            std::lock_guard lock(owner_->stats_);
            owner_->check_healthy();
            if (state.epoch != epoch_) throw std::logic_error("stale memory grant");
            for (const auto& [i, bytes] : debits_) {
                require(state.limits[i], 0);
                const auto& account = state.limits[i].account;
                checked::add(account.charged_bytes, bytes);
                checked::add(account.owned_bytes, bytes);
            }
        }
        started = true;
        acquire();
    } catch (...) {
        if (started && undo) {
            try {
                undo();
            } catch (...) {
                owner_->poison();
                owner_ = nullptr;
                throw;
            }
        }
        std::lock_guard lock(owner_->stats_);
        for (const auto& [i, bytes] : debits_) cancel(state.limits[i].account, bytes);
        owner_ = nullptr;
        throw;
    }
    std::lock_guard lock(owner_->stats_);
    for (const auto& [i, bytes] : debits_) {
        auto& account = state.limits[i].account;
        cancel(account, bytes);
        account.charged_bytes += bytes;
        account.owned_bytes += bytes;
    }
    backed_ = true;
}

void Ledger::Grant::release(const Action& fence_and_return) {
    if (!owner_ || !backed_) throw std::logic_error("memory grant is not backed");
    std::lock_guard change(owner_->transitions_);
    auto& limits = owner_->state_.limits;
    try {
        {
            std::lock_guard lock(owner_->stats_);
            for (const auto& [i, bytes] : debits_) {
                const auto& account = limits[i].account;
                if (account.owned_bytes < bytes) throw std::logic_error("memory ownership lost");
                checked::add(account.returned_bytes, bytes);
            }
        }
        fence_and_return();
    } catch (...) {
        owner_->poison();
        owner_ = nullptr;
        throw;
    }
    std::lock_guard lock(owner_->stats_);
    for (const auto& [i, bytes] : debits_) {
        auto& account = limits[i].account;
        account.owned_bytes -= bytes;
        account.returned_bytes += bytes;
    }
    owner_ = nullptr;
}

void Ledger::Grant::teardown(const Action& fence_and_return) noexcept {
    try {
        release(fence_and_return);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "memory teardown failed: %s\n", error.what());
    } catch (...) {
        std::fputs("memory teardown failed\n", stderr);
    }
}

}  // namespace seppia::admission

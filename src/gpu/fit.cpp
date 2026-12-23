#include "seppia/memory_plan.h"

#include "core/checked.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::gpu {
inline namespace v084 {
namespace {

bool valid(Resource resource) noexcept {
    return resource.id >= 0 && resource.kind <= ResourceKind::graph_keys;
}

bool covers_sources(const Snapshot& snapshot, const Limit& scope, std::size_t direct_return) {
    auto owned = scope.account.owned_bytes;
    auto pending = scope.account.pending_bytes;
    auto reserved = scope.account.pending_owned_bytes;
    if (direct_return > owned) return false;
    owned -= direct_return;
    for (const auto& source : snapshot.limits) {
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

bool project(Limit& limit, const PhaseCost& cost, Fit& fit) {
    fit.resource = limit.resource;
    if (!limit.is_resolved) {
        fit.status = FitStatus::unresolved;
        return false;
    }

    auto& account = limit.account;
    if (cost.return_bytes > account.owned_bytes) return false;
    account.owned_bytes -= cost.return_bytes;
    account.returned_bytes = checked::add(account.returned_bytes, cost.return_bytes);
    const auto gap = account.check(cost.acquire_bytes, cost.acquire_bytes);
    if (cost.return_bytes && !cost.acquire_bytes) return true;
    if (gap.physical_shortfall_bytes || gap.ownership_shortfall_bytes) {
        fit.status = FitStatus::exhausted;
        fit.is_ownership = gap.ownership_shortfall_bytes > gap.physical_shortfall_bytes;
        fit.shortfall_bytes = std::max(gap.physical_shortfall_bytes, gap.ownership_shortfall_bytes);
        return false;
    }
    account.owned_bytes = checked::add(account.owned_bytes, cost.acquire_bytes);
    account.charged_bytes = checked::add(account.charged_bytes, cost.acquire_bytes);
    return true;
}

}  // namespace

Fit plan_memory(const Snapshot& snapshot, std::span<const PhaseCost> costs) {
    Fit fit{.status = FitStatus::invalid};
    if (snapshot.limits.empty()) return fit;
    Snapshot next = snapshot;
    const auto find = [&](Resource target) {
        return std::ranges::find(next.limits, target, &Limit::resource);
    };
    for (auto it = next.limits.begin(); it != next.limits.end(); ++it) {
        fit.resource = it->resource;
        if (!valid(it->resource) || find(it->resource) != it) return fit;
        if (it->is_resolved && !covers_sources(next, *it, 0)) return fit;
        if (it->is_unified_memory && it->resource.kind != ResourceKind::device) return fit;
    }
    try {
        std::vector<std::size_t> fill_owned;
        for (const PhaseCost& cost : costs) {
            fit.phase = cost.phase;
            fit.step = cost.step;
            fit.resource = cost.resource;
            if (cost.phase > Phase::release || !valid(cost.resource)) return fit;
            const auto source = find(cost.resource);
            if (source == next.limits.end() || !source->is_resolved) {
                fit.status = FitStatus::unresolved;
                return fit;
            }
            if (source->is_unified_memory && find({ResourceKind::ram}) == next.limits.end()) {
                fit.status = FitStatus::unresolved;
                fit.resource = {ResourceKind::ram};
                return fit;
            }
            if (cost.phase == Phase::fill) {
                if (fill_owned.empty()) fill_owned.resize(next.limits.size());
                auto& extra = fill_owned[static_cast<std::size_t>(source - next.limits.begin())];
                if (cost.return_bytes > extra) return fit;
                extra = checked::add(extra - cost.return_bytes, cost.acquire_bytes);
            } else {
                fill_owned.clear();
                if (cost.return_bytes && !covers_sources(next, *source, cost.return_bytes)) return fit;
            }
            for (auto& limit : next.limits) {
                if (!admission::applies(*source, limit.resource)) continue;
                if (!project(limit, cost, fit)) return fit;
            }
        }
    } catch (const std::overflow_error&) {
        fit.status = FitStatus::overflow;
        return fit;
    }
    return {.status = FitStatus::fits, .projection = std::move(next)};
}

}  // namespace v084
}  // namespace seppia::gpu

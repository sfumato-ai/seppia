#include "seppia/memory_plan.h"

#include "core/admission.h"
#include "core/checked.h"
#include "seppia/vram.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::gpu {
inline namespace v084 {
namespace {

bool project(Limit& limit, const PhaseCost& cost, Fit& fit) {
    fit.resource = limit.resource;
    if (!limit.is_resolved) {
        fit.status = FitStatus::unresolved;
        return false;
    }

    auto& account = limit.account;
    if (cost.return_bytes > account.owned_bytes) return false;
    account.owned_bytes -= cost.return_bytes;
    if (account.observed_used_bytes > 0) {
        account.observed_used_bytes = vram::sat_sub(account.observed_used_bytes, cost.return_bytes);
    }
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
    if (account.observed_used_bytes > 0) {
        account.observed_used_bytes = checked::add(account.observed_used_bytes, cost.acquire_bytes);
    }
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
    if (const auto invalid = admission::invalid_limit(next.limits)) {
        fit.resource = *invalid;
        return fit;
    }
    try {
        std::vector<std::size_t> fill_owned;
        for (const PhaseCost& cost : costs) {
            fit.phase = cost.phase;
            fit.step = cost.step;
            fit.resource = cost.resource;
            if (cost.phase > Phase::release || !admission::valid(cost.resource)) return fit;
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
                if (cost.return_bytes && !admission::covers_sources(next.limits, *source, cost.return_bytes)) return fit;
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

#include "mem/fit.h"

#include "core/checked.h"
#include "seppia/mem.h"

#include <algorithm>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace seppia::mem {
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
        account.observed_used_bytes = sat_sub(account.observed_used_bytes, cost.return_bytes);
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

Fit simulate(const Snapshot& snapshot, std::span<const PhaseCost> costs) {
    Fit fit{.status = FitStatus::invalid};
    if (snapshot.limits.empty()) return fit;
    Snapshot next = snapshot;
    const auto find = [&](Resource target) {
        return std::ranges::find(next.limits, target, &Limit::resource);
    };
    if (const auto invalid = invalid_limit(next.limits)) {
        fit.resource = *invalid;
        return fit;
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
                if (cost.return_bytes &&
                    !covers_sources(next.limits, *source, cost.return_bytes)) {
                    return fit;
                }
            }
            for (auto& limit : next.limits) {
                if (!applies(*source, limit.resource)) continue;
                if (!project(limit, cost, fit)) return fit;
            }
        }
    } catch (const std::overflow_error&) {
        fit.status = FitStatus::overflow;
        return fit;
    }
    return {.status = FitStatus::fits, .projection = std::move(next)};
}

std::optional<int> largest_fitting(std::span<const Interval> intervals,
                                   FunctionRef<bool(int)> fits) {
    std::optional<int> best;
    for (const auto& range : intervals) {
        if (range.first < 0 || range.last < range.first) {
            throw std::invalid_argument("invalid search interval");
        }
        if (best && range.last <= *best) continue;
        int first = best ? std::max(*best + 1, range.first) : range.first;
        int last = range.last;
        if (fits(last)) {
            best = last;
            continue;
        }
        while (last > first) {
            const int point = range.is_monotone ? std::midpoint(first, last) : last - 1;
            if (fits(point)) {
                best = point;
                first = point + 1;
            } else {
                last = point;
            }
        }
    }
    return best;
}

CacheSchedule::CacheSchedule(std::span<const CacheLayer> layers) {
    if (layers.empty()) return;
    const auto& first = layers.front();
    if (first.layer >= 0 && first.floor_slots >= 0 && first.max_slots >= first.floor_slots &&
        first.weight &&
        std::ranges::all_of(layers, [&](const auto& layer) {
            return layer.floor_slots == first.floor_slots && layer.max_slots == first.max_slots &&
                   layer.weight == first.weight;
        }) &&
        std::ranges::adjacent_find(layers, std::greater_equal{}, &CacheLayer::layer) ==
            layers.end()) {
        floors_.assign(layers.size(), first.floor_slots);
        extra_slots_ = checked::mul(layers.size(), first.max_slots - first.floor_slots);
        return;
    }
    increments_.resize(layers.size());
    struct Next {
        std::size_t index;
        int count;
    };
    const auto later = [layers](Next a, Next b) {
        const auto& x = layers[a.index];
        const auto& y = layers[b.index];
        const auto left = uint64_t(a.count) * y.weight;
        const auto right = uint64_t(b.count) * x.weight;
        return left == right ? x.layer > y.layer : left > right;
    };
    std::priority_queue<Next, std::vector<Next>, decltype(later)> queue(later);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        if (layer.layer < 0 || layer.floor_slots < 0 || layer.max_slots < layer.floor_slots ||
            layer.weight == 0 ||
            std::ranges::find(layers.first(i), layer.layer, &CacheLayer::layer) !=
                layers.first(i).end()) {
            throw std::invalid_argument("invalid cache layer");
        }
        floors_.push_back(layer.floor_slots);
        if (layer.floor_slots < layer.max_slots) queue.push({i, layer.floor_slots + 1});
    }
    while (!queue.empty()) {
        auto slot = queue.top();
        queue.pop();
        extra_slots_ = checked::add(extra_slots_, 1);
        increments_[slot.index].push_back(extra_slots_);
        if (slot.count < layers[slot.index].max_slots) {
            queue.push({slot.index, slot.count + 1});
        }
    }
}

std::vector<int> CacheSchedule::prefix(std::size_t extra_slots) const {
    if (extra_slots > extra_slots_) throw std::out_of_range("cache prefix exceeds reservation");
    auto slots = floors_;
    if (increments_.empty() && !slots.empty()) {
        const auto whole = extra_slots / slots.size();
        const auto partial = extra_slots % slots.size();
        for (std::size_t i = 0; i < slots.size(); ++i) {
            slots[i] = checked::narrow<int>(checked::add(slots[i], whole + (i < partial)));
        }
        return slots;
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const auto& steps = increments_[i];
        const auto end = std::upper_bound(steps.begin(), steps.end(), extra_slots);
        slots[i] = checked::narrow<int>(checked::add(slots[i], end - steps.begin()));
    }
    return slots;
}

std::optional<Pressure> record_pressure(const Snapshot& snapshot, const Choice& choice,
                                        Phase phase, uint64_t step, Resource resource,
                                        std::optional<std::size_t> shortfall_bytes,
                                        bool is_ownership, std::size_t observed_demand_bytes) {
    if (shortfall_bytes == 0) throw std::invalid_argument("zero shortfall");
    Resource effective_resource = resource;
    auto scope = std::ranges::find(snapshot.limits, effective_resource, &Limit::resource);
    if (scope == snapshot.limits.end()) {
        if (resource.kind == ResourceKind::cgroup) {
            effective_resource = Resource{ResourceKind::ram};
        } else if (resource.kind == ResourceKind::graph_keys) {
            effective_resource = Resource{ResourceKind::device, resource.id};
        }
        scope = std::ranges::find(snapshot.limits, effective_resource, &Limit::resource);
        if (scope == snapshot.limits.end()) return {};
    }
    std::size_t live = std::max(scope->account.owned_bytes, scope->account.observed_used_bytes);
    std::optional<std::size_t> peak;
    auto scan = [&](std::span<const PhaseCost> costs, bool match_pin_grow) {
        for (const auto& cost : costs) {
            const auto owner = std::ranges::find(snapshot.limits, cost.resource, &Limit::resource);
            if (owner == snapshot.limits.end()) throw std::invalid_argument("unknown resource");
            if (!applies(*owner, effective_resource)) continue;
            if (live < cost.return_bytes) throw std::invalid_argument("unowned return in preparation");
            live = checked::add(live - cost.return_bytes, cost.acquire_bytes);
            const bool phase_ok =
                cost.phase == phase ||
                (match_pin_grow && !step && phase == Phase::prepare &&
                 effective_resource.kind == ResourceKind::pin && cost.phase == Phase::grow);
            if (phase_ok && (!step || step == cost.step)) {
                peak = std::max(peak.value_or(0), live);
            }
        }
    };
    scan(choice.prepare, false);
    if (!peak && !choice.protected_path.empty()) {
        scan(choice.protected_path, true);
    }
    if (!peak) return {};
    if (shortfall_bytes) {
        const std::size_t underestimate = sat_sub(observed_demand_bytes, *peak);
        if (underestimate > 0) {
            shortfall_bytes = sat_add(*shortfall_bytes, underestimate);
        }
    }
    return Pressure{choice.id, phase, step, effective_resource, *peak, shortfall_bytes,
                    is_ownership};
}

namespace {

bool preserves(const Choice& choice) noexcept {
    const auto& base = choice.base;
    const auto& fill = choice.capacity;
    return choice.preference.ctx_tokens > 0 && base.active_slots > 0 &&
           base.checkpoint_slots >= 0 && base.min_cached_slots >= 0 &&
           fill.active_slots >= base.active_slots &&
           fill.checkpoint_slots >= base.checkpoint_slots &&
           fill.min_cached_slots >= base.min_cached_slots &&
           fill.resident_experts >= base.resident_experts &&
           (fill.is_fully_resident || !base.is_fully_resident) &&
           (!choice.fill.empty() || (base == fill && choice.filled_path.empty()));
}

Fit evaluate(const Snapshot& snapshot, const Choice& choice) {
    if (!preserves(choice)) return {.status = FitStatus::invalid};
    auto base = simulate(snapshot, choice.prepare);
    if (!base) return base;
    if (!choice.protected_path.empty()) {
        auto path = simulate(base.projection, choice.protected_path);
        if (!path) return path;
    }
    if (choice.fill.empty()) return base;
    for (const auto& cost : choice.fill) {
        if (cost.phase != Phase::fill) return {.status = FitStatus::invalid};
    }
    auto filled = simulate(base.projection, choice.fill);
    if (!filled) return filled;
    const auto& route = choice.filled_path.empty() ? choice.protected_path : choice.filled_path;
    if (!route.empty()) {
        auto path = simulate(filled.projection, route);
        if (!path) return path;
    }
    return filled;
}

}  // namespace

ChoiceRank choice_rank(const Choice& choice) noexcept {
    ChoiceRank rank{};
    const auto& pref = choice.preference;
    const auto& cap = choice.capacity;
    rank.ctx_tokens = pref.ctx_tokens;
    rank.profile_order = pref.profile_order;
    for (int i = 0; i < 7; ++i) {
        rank.protected_work[i] = pref.protected_work[static_cast<std::size_t>(i)];
    }
    rank.uses_kv_resident = pref.uses_kv_resident;
    rank.is_fully_resident = cap.is_fully_resident;
    rank.tier_order = pref.tier_order;
    rank.has_pinned_host_table = pref.has_pinned_host_table;
    rank.allows_direct_dispatch = pref.allows_direct_dispatch;
    rank.has_compact_drafter = pref.has_compact_drafter;
    rank.has_vram_codebooks = pref.has_vram_codebooks;
    rank.prefill_chunk_tokens = pref.prefill_chunk_tokens;
    rank.working_set_order = pref.working_set_order;
    rank.resident_experts = cap.resident_experts;
    rank.min_cached_slots = cap.min_cached_slots;
    rank.vision_order = pref.vision_order;
    rank.active_slots = cap.active_slots;
    rank.upgrade_order = pref.upgrade_order;
    rank.checkpoint_slots = cap.checkpoint_slots;
    return rank;
}

bool outranks(const Choice& left, const Choice& right) noexcept {
    const int cmp = compare_choice_rank(choice_rank(left), choice_rank(right));
    if (cmp != 0) return cmp > 0;
    return left.id < right.id;
}

Frontier::Frontier(Snapshot snapshot, std::span<const Pressure> history)
    : snapshot_(std::move(snapshot)), history_(history.begin(), history.end()) {}

Fit Frontier::consider(const Choice& choice, bool publish) {
    Fit fit = evaluate(snapshot_, choice);
    if (!fit) return fit;
    std::vector<std::size_t> opaque;
    for (const auto& pressure : history_) {
        const bool same_path = choice.id.path == pressure.attempted.path;
        const auto current = record_pressure(snapshot_, choice, pressure.phase, pressure.step,
                                             pressure.resource, pressure.shortfall_bytes,
                                             pressure.is_ownership);
        const auto reduction = pressure.shortfall_bytes.value_or(1);
        if ((same_path && (choice.id.preparation == pressure.attempted.preparation || !current)) ||
            (current && (current->demand_bytes >= pressure.demand_bytes ||
                         pressure.demand_bytes - current->demand_bytes < reduction))) {
            return {.status = FitStatus::unresolved,
                    .phase = pressure.phase,
                    .step = pressure.step,
                    .resource = pressure.resource};
        }
        if (!pressure.shortfall_bytes) opaque.push_back(current ? current->demand_bytes : 0);
    }
    if (!publish) return fit;
    if (opaque.empty()) {
        if (!winner() || outranks(choice, *winner())) winner_ = choice;
        return fit;
    }
    const auto found = std::ranges::find_if(minima_, [&](const auto& entry) {
        return entry.second.id.path == choice.id.path;
    });
    if (found == minima_.end()) {
        minima_.emplace_back(std::move(opaque), choice);
    } else if (opaque < found->first ||
               (opaque == found->first && outranks(choice, found->second))) {
        *found = {std::move(opaque), choice};
    } else {
        return fit;
    }
    winner_.reset();
    for (const auto& entry : minima_) {
        if (!winner_ || outranks(entry.second, *winner_)) winner_ = entry.second;
    }
    return fit;
}

}  // namespace seppia::mem

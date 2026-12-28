#pragma once

#include "mem/admission.h"
#include "seppia/memory_plan.h"

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::gpu {

struct Interval {
    int first = 0;
    int last = 0;
    bool is_monotone = false;
};

std::optional<int> largest_fitting(std::span<const Interval> intervals,
                                   const std::function<bool(int)>& fits);

struct CacheLayer {
    int layer = 0;
    int floor_slots = 0;
    int max_slots = 0;
    uint32_t weight = 1;
};

class CacheSchedule {
  public:
    explicit CacheSchedule(std::span<const CacheLayer> layers);
    std::size_t extra_slots() const noexcept { return extra_slots_; }
    std::vector<int> prefix(std::size_t extra_slots) const;

  private:
    std::size_t extra_slots_ = 0;
    std::vector<int> floors_;
    std::vector<std::vector<std::size_t>> increments_;
};

struct Preference {
    int ctx_tokens = 0;
    std::size_t profile_order = 0;
    std::size_t working_set_order = 0;
    std::size_t tier_order = 0;
    std::size_t upgrade_order = 0;
    std::array<int, 7> protected_work{};
    bool uses_kv_resident = false;
    bool has_pinned_host_table = false;
    bool downgraded_host_table_mmap = false;
};

struct Capacity {
    bool is_fully_resident = false;
    std::size_t resident_experts = 0;
    int min_cached_slots = 0;
    int active_slots = 1;
    int checkpoint_slots = 0;

    bool operator==(const Capacity&) const = default;
};

struct PathId {
    uint64_t policy_index = 0;
    uint32_t format_rank = 0;
    bool has_drafter = false;
    bool uses_kv_resident = false;
    int static_prefix_slots = 0;

    auto operator<=>(const PathId&) const noexcept = default;
};

struct PreparationId {
    int ctx_tokens = 0;
    int max_slots = 0;
    int checkpoint_slots = 0;
    int max_spec_verify_rows = 0;
    int neural_slots = 0;
    int suffix_slots = 0;

    auto operator<=>(const PreparationId&) const noexcept = default;
};

struct ChoiceId {
    PathId path{};
    PreparationId preparation{};
    uint64_t extension = 0;

    auto operator<=>(const ChoiceId&) const noexcept = default;
};

struct Choice {
    ChoiceId id{};
    Preference preference{};
    Capacity base{};
    Capacity capacity{};
    std::vector<PhaseCost> prepare;
    std::vector<PhaseCost> protected_path;
    std::vector<PhaseCost> fill;
    std::vector<PhaseCost> filled_path;
};

struct Pressure {
    ChoiceId attempted{};
    Phase phase = Phase::prepare;
    uint64_t step = 0;
    Resource resource{};
    std::size_t demand_bytes = 0;
    std::optional<std::size_t> shortfall_bytes{};
    bool is_ownership = false;
};

std::optional<Pressure> record_pressure(const Snapshot& snapshot, const Choice& choice, Phase phase,
                                        uint64_t step, Resource resource,
                                        std::optional<std::size_t> shortfall_bytes,
                                        bool is_ownership = false,
                                        std::size_t observed_demand_bytes = 0);

template <typename PlanFn, typename OpenFn, typename OnExhaustedFn>
auto retry_on_pressure(PlanFn&& plan_fn, OpenFn&& open_fn, OnExhaustedFn&& on_exhausted) {
    std::vector<Pressure> history;
    std::exception_ptr failure;
    std::string adjustment;
    for (;;) {
        auto candidate = plan_fn(std::span<const Pressure>(history));
        if (!candidate.is_feasible) {
            if (failure) std::rethrow_exception(failure);
            throw std::runtime_error("open_engine: " + candidate.reject_reason);
        }
        auto phase = Phase::load;
        try {
            return open_fn(candidate, adjustment, phase);
        } catch (const admission::Exhausted& e) {
            failure = std::current_exception();
            on_exhausted();
            const auto constraint = record_pressure(candidate.observed, candidate.selected, phase,
                                                    0, e.resource, e.shortfall_bytes,
                                                    e.is_ownership, e.demand_bytes);
            if (!constraint) throw;
            const auto& id = constraint->attempted;
            if (std::ranges::any_of(history, [&](const auto& previous) {
                    return previous.attempted.path == id.path &&
                           previous.attempted.preparation == id.preparation;
                })) {
                throw;
            }
            history.push_back(*constraint);
            adjustment = std::string(phase == Phase::load ? "load" : "prepare") +
                         " pressure resource=" + std::to_string(static_cast<int>(e.resource.kind)) +
                         " id=" + std::to_string(e.resource.id) +
                         " path=" + std::to_string(id.path.policy_index) + ":" +
                         std::to_string(id.path.format_rank) + " shape=" +
                         std::to_string(id.preparation.ctx_tokens) + "/" +
                         std::to_string(id.preparation.max_slots) + "/" +
                         std::to_string(id.preparation.checkpoint_slots) +
                         " demand_bytes=" + std::to_string(e.demand_bytes) +
                         " projected_bytes=" + std::to_string(constraint->demand_bytes) +
                         " shortfall_bytes=" +
                         (e.shortfall_bytes ? std::to_string(*e.shortfall_bytes) : "unknown");
        }
    }
}

bool outranks(const Choice& a, const Choice& b) noexcept;

class Frontier {
  public:
    explicit Frontier(Snapshot snapshot, std::span<const Pressure> history = {});
    Fit consider(const Choice& choice, bool publish = true);
    const std::optional<Choice>& winner() const noexcept { return winner_; }

  private:
    Snapshot snapshot_;
    std::vector<Pressure> history_;
    std::optional<Choice> winner_;
    std::vector<std::pair<std::vector<std::size_t>, Choice>> minima_;
};

}  // namespace seppia::gpu

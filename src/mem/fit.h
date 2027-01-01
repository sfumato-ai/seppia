#pragma once

#include "mem/admission.h"
#include "seppia/function_ref.h"
#include "seppia/mem.h"

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::mem {

struct Interval {
    int first = 0;
    int last = 0;
    bool is_monotone = false;
};

std::optional<int> largest_fitting(std::span<const Interval> intervals,
                                   FunctionRef<bool(int)> fits);

struct CacheLayer {
    int layer = 0;
    int floor_slots = 0;
    int max_slots = 0;
    uint32_t weight = 1;
    int restore_target_slots = -1;

    constexpr int effective_restore_target() const noexcept {
        return restore_target_slots >= 0
                   ? std::clamp(restore_target_slots, floor_slots, max_slots)
                   : max_slots;
    }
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
    int prefill_chunk_tokens = 0;
    bool uses_kv_resident = false;
    bool has_pinned_host_table = false;
    bool has_compact_drafter = false;
    bool has_vram_codebooks = false;
    bool downgraded_host_table_mmap = false;
    bool allows_direct_dispatch = true;
    std::size_t vision_order = 0;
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

ChoiceRank choice_rank(const Choice& choice) noexcept;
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

}  // namespace seppia::mem

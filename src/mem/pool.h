#pragma once

#include "seppia/memory_cost.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace seppia::mem {

inline constexpr std::array<int, 7> k_slot_buckets = {1, 2, 4, 8, 16, 32, 64};

constexpr int warm_slot_bucket_count(int max_slots) noexcept {
    if (max_slots <= 1) return 1;
    int count = 0;
    for (int bucket : k_slot_buckets) {
        ++count;
        if (bucket >= max_slots) break;
    }
    return count;
}

constexpr int pick_slot_bucket(int active_slots, int max_slots = 64) noexcept {
    if (max_slots <= 1) return 1;
    const int clamped_active = active_slots < max_slots ? active_slots : max_slots;
    if (clamped_active <= 1) return 1;
    for (int bucket : k_slot_buckets) {
        if (clamped_active <= bucket) return bucket < max_slots ? bucket : max_slots;
    }
    return k_slot_buckets.back() < max_slots ? k_slot_buckets.back() : max_slots;
}

constexpr int slot_bucket_index(int bucket_slots) noexcept {
    for (std::size_t i = 0; i < k_slot_buckets.size(); ++i) {
        if (bucket_slots <= k_slot_buckets[i]) return static_cast<int>(i);
    }
    return static_cast<int>(k_slot_buckets.size() - 1);
}

inline constexpr std::array<int, 16> k_verify_bucket_rows = {
    1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};

constexpr int floor_verify_bucket_rows(int cap_rows) noexcept {
    int best_rows = 0;
    for (int rows : k_verify_bucket_rows) {
        if (rows <= cap_rows) best_rows = rows;
    }
    return best_rows;
}

constexpr int pick_verify_bucket_rows(int total_rows) noexcept {
    if (total_rows <= 0) return 0;
    for (int rows : k_verify_bucket_rows) {
        if (total_rows <= rows) return rows;
    }
    return k_verify_bucket_rows.back();
}

struct PoolConfig {
    int max_slots = 1;
    PoolGeometry kv{};
    int checkpoint_slots = 0;
    int max_spec_verify_rows = 0;
    int neural_slots = 0;
    int suffix_slots = 0;
    int prefill_chunk_tokens = 0;

    constexpr bool operator==(const PoolConfig&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<PoolConfig>);

struct PoolLimits {
    int max_slots = 1;
    int recommended_max_slots = 1;
    int target_active_slots = 1;
    int checkpoint_slots = 0;
    int target_checkpoint_slots = 0;
    int max_spec_verify_rows = 0;
    int max_neural_slots = 0;
    int max_suffix_slots = 0;
    int hybrid_max_decode_rows = 0;
    bool auto_expand_slots = false;
    bool use_multi_slot_spec = false;
    bool use_drafter_placement_neural_cap = false;
    bool checkpoint_slots_explicit = false;
    int max_decode_m = 0;
    int min_verify_rows = 0;

    constexpr bool operator==(const PoolLimits&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<PoolLimits>);

}  // namespace seppia::mem

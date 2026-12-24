#pragma once

#include <array>
#include <type_traits>

namespace seppia::gpu {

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

inline constexpr std::array<int, 16> k_verify_bucket_rows = {
    1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};

constexpr int floor_verify_bucket_rows(int cap_rows) noexcept {
    int best_rows = 0;
    for (int rows : k_verify_bucket_rows) {
        if (rows <= cap_rows) best_rows = rows;
    }
    return best_rows;
}

struct PoolConfig {
    int max_slots = 1;
    int reserved_kv_pages = 0;
    int initial_kv_pages = 0;
    int checkpoint_slots = 0;
    int max_spec_verify_rows = 0;
    int ctx_tokens = 0;
    int neural_slots = 0;
    int suffix_slots = 0;
    int prefill_chunk_tokens = 0;

    constexpr bool operator==(const PoolConfig&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<PoolConfig>);
static_assert(!std::is_polymorphic_v<PoolConfig>);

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

    constexpr bool operator==(const PoolLimits&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<PoolLimits>);
static_assert(!std::is_polymorphic_v<PoolLimits>);

}  // namespace seppia::gpu

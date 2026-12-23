#pragma once

#include "core/math.h"
#include "seppia/engine.h"
#include "seppia/memory_plan.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <type_traits>

namespace seppia::model {

struct MoePlaneSpec {
    std::size_t mapped_bytes = 0;
    std::size_t stride_bytes = 0;
    std::size_t granularity_bytes = 0;
    int fetch_scratch_slots = 0;
    int max_slots = 0;
};
static_assert(std::is_trivially_copyable_v<MoePlaneSpec>);
static_assert(!std::is_polymorphic_v<MoePlaneSpec>);

struct KvPlaneSpec {
    std::size_t mapped_bytes = 0;
    std::size_t page_stride_bytes = 0;
    std::size_t granularity_bytes = 0;
    bool is_fallback = false;
};
static_assert(std::is_trivially_copyable_v<KvPlaneSpec>);
static_assert(!std::is_polymorphic_v<KvPlaneSpec>);

struct ElasticStepInput {
    int current_mapped_pages = 0;
    int init_mapped_pages = 1;
    int max_pages = 1;
    int target_pages = 0;
    bool is_initial_map = false;
    std::size_t usable_vram_above_floor_bytes = 0;
    std::size_t reservoir_cached_bytes = 0;
    std::size_t grow_headroom_bytes = 0;
    std::size_t raw_free_vram_bytes = 0;
    std::size_t spill_lent_bytes = 0;
    bool has_spill_moe = false;
    int moe_live_slots = 0;
    int moe_floor_slots = 0;
    int moe_max_slots = 0;
};
static_assert(std::is_trivially_copyable_v<ElasticStepInput>);
static_assert(!std::is_polymorphic_v<ElasticStepInput>);

struct ElasticStepPlan {
    int clamped_target_pages = 0;
    bool is_noop = true;
    std::size_t kv_delta_bytes = 0;
    std::size_t next_spill_lent_bytes = 0;
    int next_moe_slots = 0;
    bool keep_reservoir_for_moe = false;
};
static_assert(std::is_trivially_copyable_v<ElasticStepPlan>);
static_assert(!std::is_polymorphic_v<ElasticStepPlan>);

inline std::size_t moe_plane_target_bytes(const MoePlaneSpec& mp, int slots) noexcept {
    const int capped = mp.max_slots > 0 ? std::min(slots, mp.max_slots) : slots;
    return static_cast<std::size_t>(std::max(0, mp.fetch_scratch_slots + capped)) * mp.stride_bytes;
}

inline std::size_t moe_planes_regrow_delta_bytes(std::span<const MoePlaneSpec> planes,
                                                 int next_slots) noexcept {
    std::size_t sum = 0;
    for (const MoePlaneSpec& mp : planes) {
        const std::size_t target = moe_plane_target_bytes(mp, next_slots);
        const std::size_t aligned =
            mp.granularity_bytes > 0 ? math::align_up(target, mp.granularity_bytes) : target;
        if (aligned > mp.mapped_bytes) sum += (aligned - mp.mapped_bytes);
    }
    return sum;
}

inline std::size_t moe_planes_shrink_release_bytes(std::span<const MoePlaneSpec> planes,
                                                   int next_slots) noexcept {
    std::size_t sum = 0;
    for (const MoePlaneSpec& mp : planes) {
        const std::size_t target = moe_plane_target_bytes(mp, next_slots);
        const std::size_t aligned =
            mp.granularity_bytes > 0 ? math::align_up(target, mp.granularity_bytes) : target;
        if (mp.mapped_bytes > aligned) sum += (mp.mapped_bytes - aligned);
    }
    return sum;
}

inline int plan_moe_regrow_slots(std::span<const MoePlaneSpec> planes, int live_slots,
                                 int max_slots, std::size_t avail_bytes) noexcept {
    int lo = std::clamp(live_slots, 0, max_slots);
    int hi = std::max(lo, max_slots);
    int best = lo;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (moe_planes_regrow_delta_bytes(planes, mid) <= avail_bytes) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

inline int plan_moe_shrink_slots(std::span<const MoePlaneSpec> planes, int live_slots,
                                 int floor_slots, std::size_t deficit_bytes) noexcept {
    const int clamped_floor = std::clamp(floor_slots, 0, live_slots);
    if (deficit_bytes == 0 || live_slots <= clamped_floor) return live_slots;
    int lo = clamped_floor;
    int hi = live_slots - 1;
    int best = clamped_floor;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (moe_planes_shrink_release_bytes(planes, mid) >= deficit_bytes) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

ElasticStepPlan plan_elastic_grow_step(const ElasticStepInput& in,
                                       std::span<const KvPlaneSpec> kv_planes,
                                       std::span<const MoePlaneSpec> moe_planes) noexcept;

ElasticStepPlan plan_elastic_shrink_step(const ElasticStepInput& in,
                                         std::span<const KvPlaneSpec> kv_planes,
                                         std::span<const MoePlaneSpec> moe_planes) noexcept;

struct MoeCacheBankSnapshot {
    bool has_planes = false;
    bool is_degraded = false;
    int table_count = 0;
    int live_slots = 0;
    int max_slots = 0;
};
static_assert(std::is_trivially_copyable_v<MoeCacheBankSnapshot>);
static_assert(!std::is_polymorphic_v<MoeCacheBankSnapshot>);

SpillStats summarize_spill_stats_host(const MoeCacheBankSnapshot& bank,
                                      const SpillStats* spill_moe_stats,
                                      const gpu::MemoryPlan& plan) noexcept;

}  // namespace seppia::model

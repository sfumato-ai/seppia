#pragma once

#include "seppia/engine.h"
#include "gpu/layout.h"
#include "gpu/placement.h"

#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

namespace seppia::model {

struct MoePlaneSpec {
    std::size_t mapped_bytes = 0;
    std::size_t stride_bytes = 0;
    std::size_t granularity_bytes = 0;
    int fetch_scratch_slots = 0;
    int max_slots = 0;
    bool is_fallback = false;
    std::size_t used_bytes = 0;
    std::span<const std::size_t> chunks{};
    std::size_t reserved_bytes = std::numeric_limits<std::size_t>::max();
    std::size_t layer_index = 0;
};
static_assert(std::is_trivially_copyable_v<MoePlaneSpec>);
static_assert(!std::is_polymorphic_v<MoePlaneSpec>);

struct KvPlaneSpec {
    std::size_t mapped_bytes = 0;
    std::size_t page_stride_bytes = 0;
    std::size_t granularity_bytes = 0;
    bool is_fallback = false;
    std::size_t used_bytes = 0;
    std::span<const std::size_t> chunks{};
    std::size_t reserved_bytes = std::numeric_limits<std::size_t>::max();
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

std::size_t kv_plane_target_bytes(const KvPlaneSpec& plane, int pages);
std::size_t moe_plane_target_bytes(const MoePlaneSpec& plane, int slots);
std::vector<int> fit_cache_prefix(const gpu::Snapshot& snapshot, int device,
                                  std::span<const gpu::CacheLayer> layers,
                                  std::span<const MoePlaneSpec> planes);
std::size_t moe_planes_regrow_delta_bytes(std::span<const MoePlaneSpec> planes, int next_slots);
std::size_t moe_planes_shrink_release_bytes(std::span<const MoePlaneSpec> planes, int next_slots);
int plan_moe_regrow_slots(std::span<const MoePlaneSpec> planes, int live_slots, int max_slots,
                          std::size_t avail_bytes);
int plan_moe_shrink_slots(std::span<const MoePlaneSpec> planes, int live_slots, int floor_slots,
                          std::size_t deficit_bytes);

ElasticStepPlan plan_elastic_grow_step(const ElasticStepInput& in,
                                       std::span<const KvPlaneSpec> kv_planes,
                                       std::span<const MoePlaneSpec> moe_planes);

ElasticStepPlan plan_elastic_shrink_step(const ElasticStepInput& in,
                                         std::span<const KvPlaneSpec> kv_planes,
                                         std::span<const MoePlaneSpec> moe_planes);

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

#pragma once

#include "core/admission.h"
#include "core/vmm_layout.h"
#include "seppia/engine.h"
#include "gpu/layout.h"
#include "gpu/placement.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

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
    bool shrink = false;
    int device = 0;
    std::size_t elastic_headroom_bytes = 0;
    gpu::Snapshot budget{};
    std::span<const cuda::VmmExtent> reservoir{};
    std::span<const gpu::CacheLayer> layers{};
    std::span<const int> live{};
};

struct ElasticStepPlan {
    int clamped_target_pages = 0;
    bool is_noop = true;
    std::size_t kv_delta_bytes = 0;
    std::size_t cold_bytes = 0;
    std::vector<int> counts;
    std::vector<cuda::VmmTarget> targets;
    gpu::Fit fit{};
};

struct ElasticFillCeilings {
    std::size_t floor_bytes = 0;
    std::optional<std::size_t> cap_bytes;
};

struct CacheFillResult {
    std::vector<int> requested_counts;
    std::vector<int> committed_counts;
    std::size_t requested_extra_slots = 0;
    std::size_t committed_extra_slots = 0;
    bool partial = false;
    int attempts = 0;
};

struct MoeBorrowPlan {
    std::vector<int> counts;
    std::size_t freed_bytes = 0;
};

ElasticFillCeilings compute_elastic_fill_ceilings(std::size_t vram_floor_bytes,
                                                  std::size_t budget_cap_bytes,
                                                  std::size_t cur_free_bytes,
                                                  std::size_t cur_owned_bytes,
                                                  std::size_t headroom_bytes) noexcept;

std::size_t kv_plane_target_bytes(const KvPlaneSpec& plane, int pages);
std::size_t moe_plane_target_bytes(const MoePlaneSpec& plane, int slots);
std::vector<int> fit_cache_prefix(const gpu::Snapshot& snapshot, int device,
                                  std::span<const gpu::CacheLayer> layers,
                                  std::span<const MoePlaneSpec> planes);
MoeBorrowPlan plan_moe_borrow_counts(std::span<const gpu::CacheLayer> layers,
                                     std::span<const int> live,
                                     std::span<const MoePlaneSpec> planes,
                                     std::size_t need_bytes);

template <typename ObserveFn, typename ApplyFn, typename RollbackFn>
CacheFillResult execute_cache_fill(int device, std::span<const gpu::CacheLayer> layers,
                                   std::span<const MoePlaneSpec> base_planes,
                                   ObserveFn&& observe_snapshot, ApplyFn&& apply_prefix,
                                   RollbackFn&& rollback_to_prefix) {
    constexpr int k_max_backoff_probes = 8;
    const gpu::CacheSchedule schedule(layers);
    const auto extra_of = [&](std::span<const int> counts) {
        std::size_t sum = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (counts[i] > layers[i].floor_slots) {
                sum += static_cast<std::size_t>(counts[i] - layers[i].floor_slots);
            }
        }
        return sum;
    };

    const std::vector<int> requested =
        fit_cache_prefix(observe_snapshot(), device, layers, base_planes);
    const std::size_t requested_extra = extra_of(requested);
    CacheFillResult out{
        .requested_counts = requested,
        .committed_counts = requested,
        .requested_extra_slots = requested_extra,
        .committed_extra_slots = requested_extra,
        .partial = false,
        .attempts = 0,
    };
    if (requested_extra == 0) return out;

    ++out.attempts;
    try {
        apply_prefix(requested);
        return out;
    } catch (const admission::Exhausted&) {
        rollback_to_prefix(schedule.prefix(0));
    }

    std::size_t lo = 0;
    std::size_t hi = requested_extra - 1;
    int probes = 0;

    std::size_t refreshed_extra = 0;
    try {
        refreshed_extra =
            extra_of(fit_cache_prefix(observe_snapshot(), device, layers, base_planes));
    } catch (const admission::Exhausted&) {
        refreshed_extra = 0;
    }
    if (refreshed_extra > 0 && refreshed_extra <= hi) {
        const auto counts = schedule.prefix(refreshed_extra);
        ++out.attempts;
        ++probes;
        try {
            apply_prefix(counts);
            lo = refreshed_extra;
            hi = refreshed_extra;
        } catch (const admission::Exhausted&) {
            rollback_to_prefix(schedule.prefix(lo));
            hi = refreshed_extra - 1;
        }
    }

    while (lo < hi && probes < k_max_backoff_probes) {
        const std::size_t mid = lo + (hi - lo + 1) / 2;
        const auto counts = schedule.prefix(mid);
        ++out.attempts;
        ++probes;
        try {
            apply_prefix(counts);
            lo = mid;
        } catch (const admission::Exhausted&) {
            rollback_to_prefix(schedule.prefix(lo));
            hi = mid - 1;
        }
    }

    out.committed_counts = schedule.prefix(lo);
    out.committed_extra_slots = lo;
    out.partial = lo < requested_extra;
    return out;
}

ElasticStepPlan plan_elastic_step(const ElasticStepInput& in,
                                  std::span<const KvPlaneSpec> kv_planes,
                                  std::span<const MoePlaneSpec> moe_planes);

template <typename BeforeRemapFn, typename MutateVmmFn>
bool execute_elastic_remap(const ElasticStepPlan& plan, BeforeRemapFn&& before_remap,
                           MutateVmmFn&& mutate_vmm) {
    if (plan.is_noop || !plan.fit) return false;
    if constexpr (std::is_constructible_v<bool, const BeforeRemapFn&>) {
        if (before_remap) before_remap();
    } else {
        before_remap();
    }
    mutate_vmm();
    return true;
}

struct MoeCacheBankSnapshot {
    bool has_planes = false;
    bool is_degraded = false;
    int table_count = 0;
    int live_slots = 0;
    int max_slots = 0;
    std::size_t off_gpu_expert_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MoeCacheBankSnapshot>);
static_assert(!std::is_polymorphic_v<MoeCacheBankSnapshot>);

SpillStats summarize_spill_stats_host(const MoeCacheBankSnapshot& bank,
                                      const SpillStats* spill_moe_stats,
                                      const gpu::MemoryPlan& plan) noexcept;

}  // namespace seppia::model

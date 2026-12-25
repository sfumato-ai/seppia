#pragma once

#include "core/admission.h"
#include "core/checked.h"
#include "core/vmm_layout.h"
#include "gpu/layout.h"
#include "gpu/placement.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cstddef>
#include <functional>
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
    int min_target_pages = 0;
    bool shrink = false;
    bool is_initial_map = false;
    bool is_wddm = false;
    bool release_to_driver = false;
    int device = 0;
    std::optional<std::size_t> retry_vram_floor_bytes = std::nullopt;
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

struct ElasticApplyResult {
    ElasticStepPlan plan{};
    bool applied = false;
    bool graphs_invalidated = false;
    bool oom_clamped = false;
    bool wddm_settled = false;
    bool caches_reclaimed = false;
    std::optional<std::size_t> shortfall_bytes = std::nullopt;
};

struct ElasticStepHostOps {
    std::function<gpu::Snapshot()> refresh_budget;
    std::function<std::vector<cuda::VmmExtent>()> take_pool;
    std::function<std::vector<cuda::VmmExtent>()> current_pool_extents;
    std::function<std::vector<cuda::VmmExtent>(std::span<const std::size_t> drop_indices)>
        drop_pool_indices;
    std::function<std::size_t()> pool_size;
    std::function<void()> before_remap;
    std::function<void()> reclaim_caches;
    std::function<void(std::size_t floor_bytes)> lower_floor;
    std::function<void()> settle_wddm_retry;
    std::function<std::vector<KvPlaneSpec>()> snapshot_kv;
    std::function<std::vector<MoePlaneSpec>()> snapshot_moe;
    std::function<void(std::span<const cuda::VmmTarget> targets)> transfer_vmm;
    std::function<void(std::size_t pre_pool_size, bool release_donated)> return_pool;
    std::function<bool()> is_ledger_healthy;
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

std::optional<ElasticStepPlan> plan_largest_fitting_grow(
    const ElasticStepInput& base, int min_pages, int max_pages,
    std::span<const KvPlaneSpec> kv_planes, std::span<const MoePlaneSpec> moe_planes);

ElasticApplyResult apply_elastic_step(ElasticStepInput input,
                                      std::span<const KvPlaneSpec> kv_planes,
                                      std::span<const MoePlaneSpec> moe_planes,
                                      const ElasticStepHostOps& ops);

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

struct BackoffFillResult {
    int committed_prefix = 0;
    bool hit_pressure = false;
    int attempts = 0;
};
static_assert(std::is_trivially_copyable_v<BackoffFillResult>);
static_assert(!std::is_polymorphic_v<BackoffFillResult>);

template <class TryGrowFn>
BackoffFillResult run_backoff_fill_host(int lo_prefix, int target_prefix, std::size_t layer_count,
                                        std::size_t avg_bytes_per_slot, TryGrowFn&& try_grow_to) {
    BackoffFillResult res{.committed_prefix = lo_prefix};
    if (target_prefix <= lo_prefix) return res;
    int lo = lo_prefix;
    int hi = target_prefix;
    int probe = target_prefix;
    bool first_miss = true;
    const int stop_gap = static_cast<int>(std::max<std::size_t>(1, layer_count));
    constexpr std::size_t k_jump_cushion_bytes = std::size_t{32} << 20;

    while (probe > lo) {
        ++res.attempts;
        const std::optional<std::optional<std::size_t>> fail = try_grow_to(probe);
        if (!fail.has_value()) {
            lo = probe;
            if (lo >= hi || (hi - lo) <= stop_gap) break;
            probe = lo + (hi - lo) / 2;
            if (probe <= lo) break;
            continue;
        }
        res.hit_pressure = true;
        hi = probe - 1;
        if (hi <= lo) break;
        if (first_miss) {
            first_miss = false;
            const std::size_t shortfall = fail->value_or(0);
            if (shortfall > 0 && avg_bytes_per_slot > 0) {
                const std::size_t drop_sz =
                    checked::ceil_div(checked::add(shortfall, k_jump_cushion_bytes),
                                      avg_bytes_per_slot);
                const int drop = static_cast<int>(
                    std::min<std::size_t>(drop_sz, static_cast<std::size_t>(probe - lo)));
                probe = std::max(lo, probe - std::max(1, drop));
                if (probe > lo) continue;
            }
        }
        if ((hi - lo) <= stop_gap) break;
        probe = lo + (hi - lo + 1) / 2;
        if (probe > hi) probe = hi;
    }
    res.committed_prefix = lo;
    return res;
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

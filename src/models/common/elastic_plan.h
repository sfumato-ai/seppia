#pragma once

#include "core/checked.h"
#include "mem/admission.h"
#include "mem/layout.h"
#include "mem/solver.h"
#include "mem/vmm_layout.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
    bool invalidate_before_remap = false;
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

enum class ElasticCmdKind : uint8_t {
    done = 0,
    reclaim,
    settle_wddm,
    commit_vmm,
    fail_oom,
};

struct ElasticCmd {
    ElasticCmdKind kind = ElasticCmdKind::done;
    bool trim_pools = false;
    bool reclaim_caches = false;
    bool invalidate_before_remap = false;
    std::optional<std::size_t> retry_floor_bytes{};
    std::vector<std::size_t> drop_pool_indices;
    bool prepare_remap = false;
    std::vector<cuda::VmmTarget> targets;
    bool release_donated = false;
    bool release_all_pool = false;
};

struct ElasticObservation {
    gpu::Snapshot budget{};
    std::span<const cuda::VmmExtent> pool{};
    std::span<const KvPlaneSpec> kv_planes{};
    std::span<const MoePlaneSpec> moe_planes{};
    bool vmm_commit_failed = false;
    admission::Resource failed_resource{};
    std::optional<std::size_t> failed_shortfall_bytes{};
};

class ElasticStepper {
  public:
    explicit ElasticStepper(ElasticStepInput input);

    ElasticCmd advance(const ElasticObservation& obs);
    const ElasticApplyResult& outcome() const noexcept { return outcome_; }
    ElasticApplyResult take_outcome() noexcept { return std::move(outcome_); }

  private:
    enum class Phase : uint8_t {
        initial,
        after_partial_restore_reclaim,
        after_reclaim_or_settle,
        primary_vmm_committed,
        kv_only_shrink_committed,
        bisect_moe_restore,
        finished,
    };

    bool is_partial_full_restore(std::span<const KvPlaneSpec> kv_planes) const noexcept;
    ElasticCmd finish_done(bool release_donated) noexcept;
    ElasticCmd evaluate_plan(const ElasticObservation& obs);
    ElasticCmd start_bisect_moe_restore(int mapped_pages_now, const ElasticObservation& obs);
    ElasticCmd step_bisect_moe_restore(const ElasticObservation& obs);

    ElasticStepInput input_{};
    ElasticApplyResult outcome_{};
    Phase phase_ = Phase::initial;
    bool tried_drop_unborrowed_ = false;
    bool tried_before_remap_ = false;
    bool tried_soft_reclaim_ = false;
    bool tried_cache_reclaim_ = false;
    bool tried_wddm_settle_ = false;
    bool remap_prepared_ = false;
    bool pools_trimmed_ = false;

    int bisect_mapped_pages_ = 0;
    int bisect_lo_ = 0;
    int bisect_hi_ = 0;
    int bisect_pending_mid_ = 0;
    std::vector<int> bisect_committed_counts_;
    std::vector<int> bisect_pending_counts_;
};

struct ElasticFillCeilings {
    std::size_t floor_bytes = 0;
    std::optional<std::size_t> cap_bytes;
};

struct StartupElasticFillInput {
    bool use_cuda_graphs = false;
    bool can_become_direct = false;
    int num_layers = 0;
    bool has_drafter = false;
    gpu::PoolConfig pool{};
    int expected_warm_graph_count = 0;
    std::size_t graph_pool_bytes = 0;
    std::size_t spent_graph_bytes = 0;
    int extra_resident_verify_pairs = 0;
    std::size_t bytes_to_full_direct = 0;
    std::size_t steady_primary_floor_bytes = 0;
    std::size_t cur_free_bytes = 0;
    std::size_t cur_owned_bytes = 0;
    std::optional<std::size_t> budget_cap_bytes{};
};

struct StartupElasticFillPlan {
    bool should_fill = false;
    bool allow_direct = false;
    bool expects_dual_dispatch = false;
    std::size_t planned_graph_bytes = 0;
    std::size_t second_graph_est_bytes = 0;
    std::size_t fill_headroom_bytes = 0;
    std::size_t cap_headroom_bytes = 0;
    ElasticFillCeilings fill_ceilings{};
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
StartupElasticFillPlan plan_startup_elastic_fill(const StartupElasticFillInput& in) noexcept;
void finalize_startup_fill_max_slots(std::span<gpu::CacheLayer> layers,
                                     std::span<const int> committed_counts);
std::size_t kv_plane_target_bytes(const KvPlaneSpec& plane, int pages);
std::size_t moe_plane_target_bytes(const MoePlaneSpec& plane, int slots);
constexpr bool allow_direct_expert_dispatch(bool direct_graphs_prepared,
                                            bool all_slots_direct) noexcept {
    return direct_graphs_prepared && all_slots_direct;
}

std::size_t moe_bytes_to_full_direct(std::span<const MoePlaneSpec> planes);
std::vector<int> fit_cache_prefix(const gpu::Snapshot& snapshot, int device,
                                  std::span<const gpu::CacheLayer> layers,
                                  std::span<const MoePlaneSpec> planes);
MoeBorrowPlan plan_moe_borrow_counts(std::span<const gpu::CacheLayer> layers,
                                     std::span<const int> live,
                                     std::span<const MoePlaneSpec> planes,
                                     std::size_t need_bytes);
std::vector<int> plan_moe_restore_counts(std::span<const gpu::CacheLayer> layers,
                                         std::span<const int> live,
                                         std::span<const int> desired,
                                         std::span<const MoePlaneSpec> planes,
                                         std::size_t initial_vmm_bytes,
                                         std::size_t target_lent_bytes);

template <typename ObserveFn, typename ApplyFn, typename RollbackFn>
CacheFillResult fill_cache(int device, std::span<const gpu::CacheLayer> layers,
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

template <typename BeforeRemapFn, typename MutateVmmFn>
bool commit_elastic_remap(const ElasticStepPlan& plan, BeforeRemapFn&& before_remap,  // dead-wiring-ok: test-hook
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

struct MoeCacheSnapshot {
    bool has_planes = false;
    bool is_degraded = false;
    int table_count = 0;
    int live_slots = 0;
    int max_slots = 0;
    int direct_experts = 0;
    std::size_t off_gpu_expert_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<MoeCacheSnapshot>);

SpillStats summarize_spill_stats_plan(const MoeCacheSnapshot& bank,
                                      const SpillStats* spill_moe_stats,
                                      const gpu::MemoryPlan& plan) noexcept;

}  // namespace seppia::model

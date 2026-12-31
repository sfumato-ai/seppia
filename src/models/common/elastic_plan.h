#pragma once

#include "core/checked.h"
#include "cuda/vmm_layout.h"
#include "mem/admission.h"
#include "mem/plan.h"
#include "mem/fit.h"
#include "moe/cache_plan.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models {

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

struct ElasticRequest {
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
    mem::Snapshot budget{};
    std::span<const cuda::VmmExtent> reservoir{};
    std::span<const mem::CacheLayer> layers{};
    std::span<const int> live{};
};

struct ElasticStepPlan {
    int clamped_target_pages = 0;
    bool is_noop = true;
    std::size_t kv_delta_bytes = 0;
    std::size_t cold_bytes = 0;
    std::vector<int> counts;
    std::vector<cuda::VmmTarget> targets;
    mem::Fit fit{};
};

struct ElasticOutcome {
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

enum class ElasticPhase : uint8_t {
    initial = 0,
    after_partial_restore_reclaim,
    after_reclaim_or_settle,
    primary_vmm_committed,
    kv_only_shrink_committed,
    bisect_moe_restore,
    finished,
};

struct ElasticState {
    mem::Snapshot budget{};
    std::span<const cuda::VmmExtent> pool{};
    std::span<const KvPlaneSpec> kv_planes{};
    std::span<const moe::PlaneSpec> moe_planes{};
    bool vmm_commit_failed = false;
    mem::Resource failed_resource{};
    std::optional<std::size_t> failed_shortfall_bytes{};

    ElasticOutcome outcome{};
    ElasticPhase phase = ElasticPhase::initial;
    bool tried_drop_unborrowed = false;
    bool tried_before_remap = false;
    bool tried_soft_reclaim = false;
    bool tried_cache_reclaim = false;
    bool tried_wddm_settle = false;
    bool remap_prepared = false;
    bool pools_trimmed = false;

    int bisect_mapped_pages = 0;
    int bisect_lo = 0;
    int bisect_hi = 0;
    int bisect_pending_mid = 0;
    std::vector<int> bisect_committed_counts;
    std::vector<int> bisect_pending_counts;
};

ElasticCmd step_elastic(const ElasticRequest& req, ElasticState& state);

struct ElasticFillCeilings {
    std::size_t floor_bytes = 0;
    std::optional<std::size_t> cap_bytes;
};

struct StartupElasticFillInput {
    bool use_cuda_graphs = false;
    bool can_become_direct = false;
    int num_layers = 0;
    bool has_drafter = false;
    mem::PoolConfig pool{};
    mem::WarmGraphProfile warm_graphs{};
    std::size_t graph_pool_bytes = 0;
    std::size_t spent_graph_bytes = 0;
    int extra_resident_verify_pairs = 0;
    std::size_t bytes_to_full_direct = 0;
    std::size_t steady_primary_floor_bytes = 0;
    std::size_t cur_free_bytes = 0;
    std::size_t cur_owned_bytes = 0;
    std::optional<std::size_t> budget_cap_bytes{};
    bool trim_inactive_graphs = true;
    bool embed_on_host = false;
    bool kv_is_sealed = false;
    std::size_t reserved_vram_grow_bytes = 0;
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

constexpr bool should_retain_dual_dispatch_graphs(bool has_elastic_kv,
                                                  bool has_reclaimable_moe) noexcept {
    return has_elastic_kv || has_reclaimable_moe;
}

ElasticFillCeilings compute_elastic_fill_ceilings(std::size_t vram_floor_bytes,
                                                  std::size_t budget_cap_bytes,
                                                  std::size_t cur_free_bytes,
                                                  std::size_t cur_owned_bytes,
                                                  std::size_t headroom_bytes) noexcept;
StartupElasticFillPlan plan_startup_elastic_fill(const StartupElasticFillInput& in) noexcept;
std::size_t kv_plane_target_bytes(const KvPlaneSpec& plane, int pages);

ElasticStepPlan plan_elastic_step(const ElasticRequest& in,
                                  std::span<const KvPlaneSpec> kv_planes,
                                  std::span<const moe::PlaneSpec> moe_planes);

std::optional<ElasticStepPlan> plan_largest_fitting_grow(
    const ElasticRequest& base, int min_pages, int max_pages,
    std::span<const KvPlaneSpec> kv_planes, std::span<const moe::PlaneSpec> moe_planes);

}  // namespace seppia::models

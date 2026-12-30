#pragma once

#include "core/checked.h"
#include "cuda/vmm_layout.h"
#include "kernels/moe/cache.h"
#include "mem/admission.h"
#include "mem/plan.h"
#include "mem/fit.h"
#include "seppia/engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace seppia::moe {

struct PlaneSpec {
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
static_assert(std::is_trivially_copyable_v<PlaneSpec>);

struct CacheFill {
    std::vector<int> requested_counts;
    std::vector<int> committed_counts;
    std::size_t requested_extra_slots = 0;
    std::size_t committed_extra_slots = 0;
    bool partial = false;
    int attempts = 0;
};

struct BorrowPlan {
    std::vector<int> counts;
    std::size_t freed_bytes = 0;
};

struct CacheSnapshot {
    bool has_planes = false;
    bool is_degraded = false;
    int table_count = 0;
    int live_slots = 0;
    int max_slots = 0;
    int direct_experts = 0;
    std::size_t off_gpu_expert_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<CacheSnapshot>);

struct CacheSummary {
    int live_slots = 0;
    int max_slots = 0;
    std::size_t moe_vram_used_bytes = 0;
    std::size_t spill_lent_bytes = 0;
    bool partial = false;
    std::vector<LayerResidency> layer_residency;
    int direct_experts = 0;

    bool is_degraded() const noexcept {
        return partial || (max_slots > 0 && live_slots < max_slots) || spill_lent_bytes > 0;
    }
};

constexpr bool allow_direct_expert_dispatch(bool direct_graphs_prepared,
                                            bool all_slots_direct) noexcept {
    return direct_graphs_prepared && all_slots_direct;
}

constexpr int spill_vmm_cap_slots(int vram_slots, int experts, bool elastic_layer) noexcept {
    if (!elastic_layer || experts <= 1) return vram_slots;
    return std::max(vram_slots, experts - 1);
}

void finalize_startup_fill_max_slots(std::span<mem::CacheLayer> layers,
                                     std::span<const int> committed_counts);
std::size_t plane_target_bytes(const PlaneSpec& plane, int slots);
std::size_t bytes_to_full_direct(std::span<const PlaneSpec> planes);
std::vector<int> fit_cache_prefix(const mem::Snapshot& snapshot, int device,
                                  std::span<const mem::CacheLayer> layers,
                                  std::span<const PlaneSpec> planes);
BorrowPlan plan_borrow_counts(std::span<const mem::CacheLayer> layers,
                                     std::span<const int> live,
                                     std::span<const PlaneSpec> planes,
                                     std::size_t need_bytes);
std::vector<int> plan_restore_counts(std::span<const mem::CacheLayer> layers,
                                         std::span<const int> live,
                                         std::span<const int> desired,
                                         std::span<const PlaneSpec> planes,
                                         std::size_t initial_vmm_bytes,
                                         std::size_t target_lent_bytes);
SpillStats summarize_spill_stats_plan(const CacheSnapshot& cache,
                                      const SpillStats* spill_moe_stats,
                                      const mem::MemoryPlan& plan) noexcept;

template <typename ObserveFn, typename ApplyFn, typename RollbackFn>
CacheFill fill_cache(int device, std::span<const mem::CacheLayer> layers,
                     std::span<const PlaneSpec> base_planes, ObserveFn&& observe_snapshot,
                     ApplyFn&& apply_prefix, RollbackFn&& rollback_to_prefix) {
    constexpr int k_max_backoff_probes = 8;
    const mem::CacheSchedule schedule(layers);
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
    CacheFill out{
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
    } catch (const mem::Exhausted&) {
        rollback_to_prefix(schedule.prefix(0));
    }

    std::size_t lo = 0;
    std::size_t hi = requested_extra - 1;
    int probes = 0;

    std::size_t refreshed_extra = 0;
    try {
        refreshed_extra =
            extra_of(fit_cache_prefix(observe_snapshot(), device, layers, base_planes));
    } catch (const mem::Exhausted&) {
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
        } catch (const mem::Exhausted&) {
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
        } catch (const mem::Exhausted&) {
            rollback_to_prefix(schedule.prefix(lo));
            hi = mid - 1;
        }
    }

    out.committed_counts = schedule.prefix(lo);
    out.committed_extra_slots = lo;
    out.partial = lo < requested_extra;
    return out;
}

inline constexpr std::size_t k_nvme_stage_min_bytes = std::size_t{16} << 20;

inline std::size_t nvme_stage_slab_bytes(std::size_t max_plane_stride_bytes,
                                         std::size_t page_bytes) {
    if (!max_plane_stride_bytes) return 0;
    const std::size_t align = page_bytes ? page_bytes : std::size_t{4096};
    const std::size_t single_aligned =
        checked::align_up(checked::add(max_plane_stride_bytes, align), align);
    return std::max(single_aligned, checked::align_up(k_nvme_stage_min_bytes, align));
}

inline std::size_t expert_plane_bytes(std::size_t stride, int slots, std::size_t unit = 0) {
    const auto bytes = checked::mul(stride, slots);
    return unit ? checked::align_up(bytes, unit) : bytes;
}

inline mem::TierBytes measure_expert_tier(const mem::LayerExpertFootprint& layer, int lru, int ram,
                                          std::size_t device_unit, std::size_t page_bytes) {
    if (layer.resident_only || layer.fetch_slots <= 0 || ram < 0 || ram > layer.experts ||
        (ram && !page_bytes)) {
        throw std::invalid_argument("invalid expert tier geometry");
    }
    mem::TierBytes cost{};
    cost.device_bytes = kernels::moe::cache::bytes(layer.experts, lru, layer.fetch_slots);
    std::size_t slab = 0;
    for (const auto stride : layer.plane_strides) {
        if (!stride) continue;
        slab = checked::add(slab, stride);
        const auto device = expert_plane_bytes(stride, lru + layer.fetch_slots, device_unit);
        const auto pinned = expert_plane_bytes(stride, ram, page_bytes);
        cost.device_bytes = checked::add(cost.device_bytes, device);
        cost.pinned_bytes = checked::add(cost.pinned_bytes, pinned);
        cost.shared_stage_bytes = std::max(cost.shared_stage_bytes, stride);
    }
    if (!slab || slab != layer.expert_slab_bytes) {
        throw std::invalid_argument("inconsistent expert plane strides");
    }
    if (ram < layer.experts && page_bytes && cost.shared_stage_bytes) {
        cost.shared_pinned_stage_bytes =
            nvme_stage_slab_bytes(cost.shared_stage_bytes, page_bytes);
    }
    return cost;
}

inline constexpr double k_ema_decay_short = 0.9785720620877001;
inline constexpr double k_ema_decay_long = 0.9999653432599562;
inline constexpr uint64_t k_min_profile_tokens = 256;
inline constexpr uint32_t k_max_profile_layers = 512;
inline constexpr uint32_t k_max_profile_experts = 4096;

enum class SwapState : uint8_t {
    idle = 0,
    usage_in_flight = 1,
    demote_copy = 2,
    promote_copy = 3,
    finalize = 4,
};

struct ExpertSwapCandidate {
    int layer = 0;
    int promote_expert = -1;
    int demote_expert = -1;
    int active_rows = 0;
    float score_delta = 0.0f;
};

struct SizeClassFloorInput {
    int layer = 0;
    uint16_t size_class_id = 0;
    std::size_t slab_bytes = 0;
    int max_extra_slots = 0;
};

struct ExpertUsageProfile {
    uint64_t model_hash = 0;
    uint64_t total_tokens = 0;
    std::vector<std::vector<float>> scores;
};

class ExpertTierSchedule {
  public:
    ExpertTierSchedule() = default;
    explicit ExpertTierSchedule(std::span<const int> experts_per_layer, uint64_t model_hash = 0);

    ExpertTierSchedule(const ExpertTierSchedule&) = delete;
    ExpertTierSchedule& operator=(const ExpertTierSchedule&) = delete;

    void reset(std::span<const int> experts_per_layer, uint64_t model_hash = 0);
    // dead-wiring-ok: moved from models/common; unit-tested
    void record_hits(int layer, std::span<const int32_t> expert_ids, uint64_t tokens = 1);
    // dead-wiring-ok: moved from models/common; unit-tested
    float combined_score(int layer, int expert) const;
    uint64_t total_tokens() const noexcept;

    std::vector<ExpertSwapCandidate> pick_swaps(int layer, std::span<const uint8_t> is_resident,
                                                int max_swaps, int active_rows = 1) const;

    SwapState swap_state() const noexcept;
    bool try_start_swap();
    bool advance_swap(SwapState expected, SwapState next);
    void unwind_swap() noexcept;

    bool start_vmm_reclaim();
    void end_vmm_reclaim() noexcept;
    // dead-wiring-ok: moved from models/common; unit-tested
    bool is_vmm_reclaim_active() const noexcept;

    // dead-wiring-ok: moved from models/common; unit-tested
    ExpertUsageProfile snapshot_profile() const;
    // dead-wiring-ok: moved from models/common; unit-tested
    void apply_profile(const ExpertUsageProfile& profile);

  private:
    struct LayerEma {
        std::vector<float> ema_short;
        std::vector<float> ema_long;
    };

    mutable std::mutex mu_;
    uint64_t model_hash_ = 0;
    uint64_t total_tokens_ = 0;
    std::vector<LayerEma> layers_;
    SwapState swap_state_ = SwapState::idle;
    bool vmm_reclaim_active_ = false;
};

// dead-wiring-ok: moved from models/common; unit-tested
std::vector<ExpertSwapCandidate> bus_by_rows(std::span<const ExpertSwapCandidate> candidates);

// dead-wiring-ok: moved from models/common; unit-tested
std::vector<int> compute_size_class_floor(std::span<const SizeClassFloorInput> layers,
                                          std::size_t budget_bytes);

// dead-wiring-ok: moved from models/common; unit-tested
bool save_usage_profile(const std::filesystem::path& path, const ExpertUsageProfile& profile);

// dead-wiring-ok: moved from models/common; unit-tested
ExpertUsageProfile load_usage_profile(const std::filesystem::path& path,
                                      uint64_t expected_model_hash,
                                      std::span<const int> expected_experts_per_layer = {});

}  // namespace seppia::moe

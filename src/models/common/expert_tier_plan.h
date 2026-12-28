#pragma once

#include "core/checked.h"
#include "kernels/moe/cache.h"
#include "mem/layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::models {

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

inline gpu::TierBytes measure_expert_tier(const gpu::LayerExpertFootprint& layer, int lru, int ram,
                                          std::size_t device_unit, std::size_t page_bytes) {
    if (layer.resident_only || layer.fetch_slots <= 0 || ram < 0 || ram > layer.experts ||
        (ram && !page_bytes)) {
        throw std::invalid_argument("invalid expert tier geometry");
    }
    gpu::TierBytes cost{};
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
    void record_hits(int layer, std::span<const int32_t> expert_ids, uint64_t tokens = 1);
    float combined_score(int layer, int expert) const;
    uint64_t total_tokens() const noexcept;

    std::vector<ExpertSwapCandidate> select_swaps(int layer,
                                                  std::span<const uint8_t> is_resident,
                                                  int max_swaps,
                                                  int active_rows = 1) const;

    SwapState swap_state() const noexcept;
    bool try_begin_swap();
    bool advance_swap(SwapState expected, SwapState next);
    void unwind_swap() noexcept;

    bool begin_vmm_reclaim();
    void end_vmm_reclaim() noexcept;
    bool is_vmm_reclaim_active() const noexcept;

    ExpertUsageProfile snapshot_profile() const;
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

std::vector<ExpertSwapCandidate> bus_by_rows(std::span<const ExpertSwapCandidate> candidates);

std::vector<int> compute_size_class_floor(std::span<const SizeClassFloorInput> layers,
                                          std::size_t budget_bytes);

bool save_usage_profile(const std::filesystem::path& path, const ExpertUsageProfile& profile);

ExpertUsageProfile load_usage_profile(const std::filesystem::path& path,
                                      uint64_t expected_model_hash,
                                      std::span<const int> expected_experts_per_layer = {});

}  // namespace seppia::models

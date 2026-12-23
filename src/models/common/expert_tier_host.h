#pragma once

#include "core/checked.h"
#include "gpu/layout.h"
#include "kernels/moe/cache_host.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace seppia::models {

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
            checked::align_up(checked::add(cost.shared_stage_bytes, page_bytes), page_bytes);
    }
    return cost;
}

}  // namespace seppia::models

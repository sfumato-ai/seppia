#pragma once

#include "gpu/layout.h"
#include "seppia/engine.h"

#include <cstdint>
#include <span>

namespace seppia::engine {

struct MemoryMapInput {
    const LiveStats* stats = nullptr;
    const gpu::MemoryPlan* plan = nullptr;
    int device_index = 0;
    uint64_t host_total_bytes = 0;
    uint64_t host_used_bytes = 0;
    uint64_t host_pin_cap_bytes = 0;
    uint64_t host_pinned_bytes = 0;
    std::span<const LayerResidency> layer_residency{};
};

MemoryMap build_memory_map(const MemoryMapInput& in);

}  // namespace seppia::engine

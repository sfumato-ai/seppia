#pragma once

#include "cuda/heap.h"
#include "cuda/vmm.h"
#include "models/common/elastic_plan.h"
#include "moe/cache.h"
#include "moe/spill.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>

namespace seppia::spec {
class Drafter;
}

namespace seppia::models {

class Model;

struct KvVmmPlane {
    cuda::Heap* heap = nullptr;
    void* base = nullptr;
    std::size_t page_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvVmmPlane>);

struct ElasticVmmContext {
    std::span<const KvVmmPlane> kv_planes;
    cuda::VmmReservoir* reservoir = nullptr;
    moe::Cache* moe_cache = nullptr;
    moe::Spill* spill_moe = nullptr;
    Model* model = nullptr;
    spec::Drafter* drafter = nullptr;
    std::uint32_t* kv_generation = nullptr;
    Stream stream = nullptr;
    std::span<const Stream> aux_sync_streams{};
    std::size_t vram_floor_bytes = 0;
    std::optional<std::size_t> retry_vram_floor_bytes = std::nullopt;
    std::size_t elastic_headroom_bytes = 0;
    int init_mapped_pages = 1;
    int max_pages = 1;
    int current_mapped_pages = 0;
    int min_target_pages = 0;
    bool is_initial_map = false;
    bool is_wddm = false;
    bool release_to_driver = false;
    bool invalidate_before_remap = false;
    const char* log_prefix = "vmm";
};

struct ElasticVmmOutcome {
    int mapped_pages = 0;
    int prev_moe_slots = 0;
    int next_moe_slots = 0;
    bool graphs_invalidated = false;
    bool oom_clamped = false;
};
static_assert(std::is_trivially_copyable_v<ElasticVmmOutcome>);

ElasticVmmOutcome elastic_vmm_grow(const ElasticVmmContext& ctx, int target_pages);
ElasticVmmOutcome elastic_vmm_shrink(const ElasticVmmContext& ctx, int target_pages);

}  // namespace seppia::models

#pragma once

#include "core/heap.h"
#include "core/math.h"
#include "core/vmm.h"
#include "models/common/elastic_vmm_host.h"
#include "seppia/engine.h"
#include "gpu/layout.h"
#include "seppia/expert_types.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::kernels::moe::cache {
struct Stats;
struct Table;
}

namespace seppia::models {
class SpillMoe;
}

namespace seppia::model {

struct MoeCacheView {
    std::vector<gpu::CacheLayer> layers;
    std::vector<int> live;
    std::vector<MoePlaneSpec> planes;
    std::vector<cuda::Heap*> heaps;

    ElasticStepPlan apply(ElasticStepInput input, std::span<const KvPlaneSpec> kv,
                          std::span<cuda::Heap* const> ordered, cuda::VmmReservoir* reservoir,
                          const std::function<void()>& before_remap = {}) const;
};

struct MoeCachePlane {
    cuda::Heap heap;
    std::size_t stride_bytes = 0;
    std::size_t chunk_bytes = 0;
    int fetch_scratch_slots = 0;
    int max_slots = 0;
    std::size_t layer_index = 0;

    MoePlaneSpec spec() const noexcept {
        return MoePlaneSpec{
            .mapped_bytes = heap.mapped_bytes(),
            .stride_bytes = stride_bytes,
            .granularity_bytes = heap.granularity_bytes(),
            .fetch_scratch_slots = fetch_scratch_slots,
            .max_slots = max_slots,
            .is_fallback = heap.is_fallback(),
            .used_bytes = heap.used_bytes(),
            .chunks = heap.chunk_sizes(),
            .reserved_bytes = heap.reserved_bytes(),
            .layer_index = layer_index,
        };
    }
};

struct MoeCacheBank {
    std::vector<MoeCachePlane> planes;
    std::vector<gpu::CacheLayer> layers;
    std::vector<kernels::moe::cache::Table*> tables;
    std::vector<int> layer_live_slots;
    std::vector<int> layer_max_slots;
    int max_slots = 0;
    int live_slots = 0;
    int floor_slots = 0;
    std::size_t runtime_headroom_bytes = 0;
    models::SpillMoe* spill = nullptr;
    bool partial = false;

    bool has_planes() const noexcept { return !planes.empty(); }
    bool is_degraded() const noexcept {
        if (!has_planes()) return false;
        if (partial) return true;
        if (layer_live_slots.size() == layer_max_slots.size() && !layer_live_slots.empty()) {
            for (std::size_t i = 0; i < layer_live_slots.size(); ++i) {
                if (layer_live_slots[i] < layer_max_slots[i]) return true;
            }
            return false;
        }
        return live_slots < max_slots;
    }

    std::size_t add_layer(int id, int experts, int slots, int fetch, int floor, bool elastic,
                          kernels::Expert& weights, kernels::moe::cache::Table& table,
                          std::span<const cuda::PinnedHost> pinned, cuda::Heap& storage,
                          Stream stream);
    void bind_spill(models::SpillMoe& owner);
    void report(std::span<gpu::LayerExpertPlan> placement) const;
    void fill(int device, Stream stream, const std::function<void(bool)>& bind_dispatch);
    std::size_t borrow_for_headroom(std::size_t need_bytes, Stream stream,
                                    std::vector<int>& prev_counts_out,
                                    const std::function<void()>& before_remap = {});
    void restore_borrowed(std::span<const int> prev_counts, Stream stream);
    MoeCacheView cache_view();
    void commit_slots(std::span<const int> counts, Stream stream);

  private:
    void sync_slot_summary() noexcept;
};

struct KvVmmPlane {
    cuda::Heap* heap = nullptr;
    void* base = nullptr;
    std::size_t page_stride_bytes = 0;
    std::size_t chunk_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvVmmPlane>);

struct ElasticVmmContext {
    std::span<const KvVmmPlane> kv_planes;
    cuda::VmmReservoir* reservoir = nullptr;
    MoeCacheBank* moe_bank = nullptr;
    models::SpillMoe* spill_moe = nullptr;
    Stream stream = nullptr;
    Stream aux_sync_stream = nullptr;
    std::size_t vram_floor_bytes = 0;
    std::size_t elastic_headroom_bytes = 0;
    int init_mapped_pages = 1;
    int max_pages = 1;
    int current_mapped_pages = 0;
    bool is_initial_map = false;
    const char* log_prefix = "vmm";
    std::function<void()> before_remap{};
};

struct ElasticVmmResult {
    int mapped_pages = 0;
    int prev_moe_slots = 0;
    int next_moe_slots = 0;
    bool graphs_invalidated = false;
    bool oom_clamped = false;
};
static_assert(std::is_trivially_copyable_v<ElasticVmmResult>);

struct ElasticVmmController {
    static ElasticVmmResult grow(const ElasticVmmContext& ctx, int target_pages);
    static ElasticVmmResult shrink(const ElasticVmmContext& ctx, int target_pages);
};
static_assert(!std::is_polymorphic_v<ElasticVmmController>);

}  // namespace seppia::model

namespace seppia::models {
struct ElasticCacheState;
}

namespace seppia::model {
models::ElasticCacheState summarize_elastic_cache_state(const MoeCacheBank& bank,
                                                        const models::SpillMoe* spill) noexcept;
SpillStats summarize_spill_stats(const MoeCacheBank& bank, const models::SpillMoe* spill,
                                 const gpu::MemoryPlan& plan) noexcept;
void report_moe_cache_stats(std::string_view tag,
                            std::span<const kernels::moe::cache::Stats* const> stat_ptrs,
                            Stream stream) noexcept;
}  // namespace seppia::model

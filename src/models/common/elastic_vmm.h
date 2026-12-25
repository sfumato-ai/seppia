#pragma once

#include "core/heap.h"
#include "core/math.h"
#include "core/vmm.h"
#include "gpu/layout.h"
#include "models/common/elastic_vmm_host.h"
#include "seppia/engine.h"
#include "seppia/expert_types.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::draft {
class Drafter;
}

namespace seppia::kernels::moe::cache {
struct Stats;
struct Table;
}

namespace seppia::models {
class SpillMoe;
}

namespace seppia::model {

struct FillElasticResult {
    std::vector<int> counts;
    bool hit_pressure = false;
};

FillElasticResult fill_elastic_prefix(int device, Stream stream,
                                      std::span<const gpu::CacheLayer> layers,
                                      std::span<const MoePlaneSpec> base_planes,
                                      std::span<cuda::Heap* const> heaps,
                                      std::span<const int> current_live = {});

struct MoeCacheView {
    std::vector<gpu::CacheLayer> layers;
    std::vector<int> live;
    std::vector<MoePlaneSpec> planes;
    std::vector<cuda::Heap*> heaps;

    ElasticApplyResult apply(ElasticStepInput input, std::span<const KvPlaneSpec> kv,
                             std::span<cuda::Heap* const> ordered, cuda::VmmReservoir* reservoir,
                             Stream stream = nullptr,
                             const std::function<void()>& before_remap = {},
                             const std::function<void()>& reclaim_caches = {},
                             const std::function<void(std::size_t)>& lower_floor = {},
                             const std::function<std::vector<KvPlaneSpec>()>& snapshot_kv = {},
                             const std::function<std::vector<MoePlaneSpec>()>& snapshot_moe = {}) const;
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
    void bind_dispatch_change(std::function<void(bool)> fn) noexcept {
        on_dispatch_change_ = std::move(fn);
    }
    void report(std::span<gpu::LayerExpertPlan> placement) const;
    void fill(int device, Stream stream, const std::function<void(bool)>& bind_dispatch);
    MoeCacheView cache_view();
    void commit_slots(std::span<const int> counts, Stream stream);

    std::size_t lent_bytes() const noexcept { return lent_bytes_; }
    std::size_t lend_vram(std::size_t target_lent_bytes, Stream stream,
                          cuda::VmmReservoir* reservoir = nullptr);
    void restore_vram(Stream stream);

  private:
    std::size_t current_mapped_bytes() const noexcept;
    void sync_slot_summary() noexcept;

    std::function<void(bool)> on_dispatch_change_{};
    std::vector<int> desired_live_slots_{};
    std::size_t initial_vmm_bytes_ = 0;
    std::size_t lent_bytes_ = 0;
};

struct KvVmmPlane {
    cuda::Heap* heap = nullptr;
    void* base = nullptr;
    std::size_t page_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvVmmPlane>);

struct ElasticVmmContext {
    std::span<const KvVmmPlane> kv_planes;
    cuda::VmmReservoir* reservoir = nullptr;
    MoeCacheBank* moe_bank = nullptr;
    models::SpillMoe* spill_moe = nullptr;
    draft::Drafter* drafter = nullptr;
    Stream stream = nullptr;
    std::span<const Stream> aux_sync_streams{};
    std::size_t vram_floor_bytes = 0;
    std::optional<std::size_t> retry_vram_floor_bytes = std::nullopt;
    int init_mapped_pages = 1;
    int max_pages = 1;
    int current_mapped_pages = 0;
    int min_target_pages = 0;
    bool is_initial_map = false;
    bool is_wddm = false;
    bool release_to_driver = false;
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

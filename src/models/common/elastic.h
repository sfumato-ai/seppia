#pragma once

#include "core/math.h"
#include "cuda/heap.h"
#include "cuda/vmm.h"
#include "mem/layout.h"
#include "models/common/elastic_plan.h"
#include "seppia/engine.h"
#include "seppia/expert_types.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
class Model;
class SpillMoe;
struct ElasticCacheState;
}

namespace seppia::model {

struct MoeCacheView {
    std::vector<gpu::CacheLayer> layers;
    std::vector<int> live;
    std::vector<MoePlaneSpec> planes;
    std::vector<cuda::Heap*> heaps;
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

struct MoeCache {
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
    bool can_become_direct() const noexcept;
    std::size_t bytes_to_full_direct() const;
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
    void bind_dispatch_owner(models::Model* owner) noexcept { dispatch_owner_ = owner; }
    int direct_experts() const noexcept;
    void report(std::span<gpu::LayerExpertPlan> placement) const;
    template <typename BindDispatchFn>
    void fill(int device, Stream stream, BindDispatchFn&& bind_dispatch, bool allow_direct = true);
    void fill(int device, Stream stream, bool allow_direct = true);
    void finalize_floor_slots();
    MoeCacheView cache_view();
    void commit_slots(std::span<const int> counts, Stream stream);

    std::size_t lent_bytes() const noexcept { return lent_bytes_; }
    std::size_t lend_vram(std::size_t target_lent_bytes, Stream stream,
                          cuda::VmmReservoir* reservoir = nullptr);
    void restore_vram(std::size_t target_lent_bytes, Stream stream);
    void restore_vram(Stream stream) { restore_vram(0, stream); }

  private:
    struct FillPassResult {
        std::vector<int> counts;
        bool ready_for_direct = false;
        bool partial = false;
        int kept_min = 0;
        int req_min = 0;
    };
    bool fill_prepare(int device, Stream stream);
    FillPassResult fill_pass(int device, Stream stream, bool remap_only);
    void fill_verify_device(int device, Stream stream);
    void fill_rollback_direct(int device, Stream stream);
    void fill_finalize_counts(std::span<const int> counts, bool partial, int kept_min, int req_min);

    std::size_t mapped_bytes() const noexcept;
    void sync_slot_summary() noexcept;

    models::Model* dispatch_owner_ = nullptr;
    std::vector<int> desired_live_slots_{};
    std::size_t initial_vmm_bytes_ = 0;
    std::size_t lent_bytes_ = 0;
    bool direct_dispatch_ready_ = false;
};

template <typename BindDispatchFn>
void MoeCache::fill(int device, Stream stream, BindDispatchFn&& bind_dispatch, bool allow_direct) {
    if (!fill_prepare(device, stream)) return;
    std::vector<int> counts;
    bool remap_only = !allow_direct;
    direct_dispatch_ready_ = false;
    bool partial = false;
    int kept_min = 0;
    int req_min = 0;
    for (;;) {
        FillPassResult pass = fill_pass(device, stream, remap_only);
        counts = std::move(pass.counts);
        partial = pass.partial;
        kept_min = pass.kept_min;
        req_min = pass.req_min;
        if (pass.ready_for_direct && !remap_only) {
            try {
                bind_dispatch(true, false);
                fill_verify_device(device, stream);
                direct_dispatch_ready_ = true;
            } catch (const admission::Exhausted&) {
                remap_only = true;
                direct_dispatch_ready_ = false;
                fill_rollback_direct(device, stream);
                bind_dispatch(false, true);
                fill_verify_device(device, stream);
                continue;
            }
        }
        break;
    }
    fill_finalize_counts(counts, partial, kept_min, req_min);
}

struct KvVmmPlane {
    cuda::Heap* heap = nullptr;
    void* base = nullptr;
    std::size_t page_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvVmmPlane>);

struct ElasticVmmContext {
    std::span<const KvVmmPlane> kv_planes;
    cuda::VmmReservoir* reservoir = nullptr;
    MoeCache* moe_bank = nullptr;
    models::SpillMoe* spill_moe = nullptr;
    models::Model* model = nullptr;
    draft::Drafter* drafter = nullptr;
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
static_assert(!std::is_polymorphic_v<ElasticVmmContext>);

struct ElasticVmmResult {
    int mapped_pages = 0;
    int prev_moe_slots = 0;
    int next_moe_slots = 0;
    bool graphs_invalidated = false;
    bool oom_clamped = false;
};
static_assert(std::is_trivially_copyable_v<ElasticVmmResult>);

ElasticVmmResult elastic_vmm_grow(const ElasticVmmContext& ctx, int target_pages);
ElasticVmmResult elastic_vmm_shrink(const ElasticVmmContext& ctx, int target_pages);
ElasticApplyResult elastic_restore_moe_view(const MoeCacheView& view, int device,
                                            cuda::VmmReservoir* reservoir, Stream stream,
                                            models::SpillMoe* spill_moe = nullptr);

models::ElasticCacheState summarize_elastic_cache_state(const MoeCache& bank,
                                                        const models::SpillMoe* spill) noexcept;
SpillStats summarize_spill_stats(const MoeCache& bank, const models::SpillMoe* spill,
                                 const gpu::MemoryPlan& plan) noexcept;
void report_moe_cache_stats(std::string_view tag,
                            std::span<const kernels::moe::cache::Stats* const> stat_ptrs,
                            Stream stream) noexcept;

}  // namespace seppia::model

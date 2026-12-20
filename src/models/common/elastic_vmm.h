#pragma once

#include "core/heap.h"
#include "core/math.h"
#include "core/vmm.h"
#include "seppia/memory_plan.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::kernels::moe::cache {
struct Table;
}

namespace seppia::models {
class SpillMoe;
}

namespace seppia::model {

struct MoePlaneSpec {
    std::size_t mapped_bytes = 0;
    std::size_t stride_bytes = 0;
    std::size_t granularity_bytes = 0;
    int fetch_scratch_slots = 0;
    int max_slots = 0;
};
static_assert(std::is_trivially_copyable_v<MoePlaneSpec>);

inline std::size_t moe_plane_target_bytes(const MoePlaneSpec& mp, int slots) noexcept {
    const int capped = mp.max_slots > 0 ? std::min(slots, mp.max_slots) : slots;
    return static_cast<std::size_t>(std::max(0, mp.fetch_scratch_slots + capped)) * mp.stride_bytes;
}

inline std::size_t moe_planes_regrow_delta_bytes(std::span<const MoePlaneSpec> planes,
                                                 int next_slots) noexcept {
    std::size_t sum = 0;
    for (const MoePlaneSpec& mp : planes) {
        const std::size_t target = moe_plane_target_bytes(mp, next_slots);
        const std::size_t aligned =
            mp.granularity_bytes > 0 ? math::align_up(target, mp.granularity_bytes) : target;
        if (aligned > mp.mapped_bytes) sum += (aligned - mp.mapped_bytes);
    }
    return sum;
}

inline std::size_t moe_planes_shrink_release_bytes(std::span<const MoePlaneSpec> planes,
                                                   int next_slots) noexcept {
    std::size_t sum = 0;
    for (const MoePlaneSpec& mp : planes) {
        const std::size_t target = moe_plane_target_bytes(mp, next_slots);
        const std::size_t aligned =
            mp.granularity_bytes > 0 ? math::align_up(target, mp.granularity_bytes) : target;
        if (mp.mapped_bytes > aligned) sum += (mp.mapped_bytes - aligned);
    }
    return sum;
}

inline int plan_moe_regrow_slots(std::span<const MoePlaneSpec> planes, int live_slots,
                                 int max_slots, std::size_t avail_bytes) noexcept {
    int lo = std::clamp(live_slots, 0, max_slots);
    int hi = std::max(lo, max_slots);
    int best = lo;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (moe_planes_regrow_delta_bytes(planes, mid) <= avail_bytes) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

inline int plan_moe_shrink_slots(std::span<const MoePlaneSpec> planes, int live_slots,
                                 int floor_slots, std::size_t deficit_bytes) noexcept {
    const int clamped_floor = std::clamp(floor_slots, 0, live_slots);
    if (deficit_bytes == 0 || live_slots <= clamped_floor) return live_slots;
    int lo = clamped_floor;
    int hi = live_slots - 1;
    int best = clamped_floor;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (moe_planes_shrink_release_bytes(planes, mid) >= deficit_bytes) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

struct MoeCachePlane {
    cuda::Heap heap;
    std::size_t stride_bytes = 0;
    std::size_t chunk_bytes = 0;
    int fetch_scratch_slots = 0;
    int max_slots = 0;

    MoePlaneSpec spec() const noexcept {
        return MoePlaneSpec{
            .mapped_bytes = heap.mapped_bytes(),
            .stride_bytes = stride_bytes,
            .granularity_bytes = heap.granularity_bytes(),
            .fetch_scratch_slots = fetch_scratch_slots,
            .max_slots = max_slots,
        };
    }
};

struct MoeCacheBank {
    std::vector<MoeCachePlane> planes;
    std::vector<kernels::moe::cache::Table*> tables;
    int max_slots = 0;
    int live_slots = 0;
    int floor_slots = 0;

    bool has_planes() const noexcept { return !planes.empty() && max_slots > 0; }
    bool is_degraded() const noexcept { return has_planes() && live_slots < max_slots; }

    bool set_slots(int target_slots, Stream stream, cuda::VmmReservoir* reservoir = nullptr,
                   Stream aux_sync_stream = nullptr);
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
    std::size_t grow_headroom_bytes = gpu::k_kv_grow_headroom_bytes;
    int init_mapped_pages = 1;
    int max_pages = 1;
    int current_mapped_pages = 0;
    bool is_initial_map = false;
    const char* log_prefix = "vmm";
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
}  // namespace seppia::model

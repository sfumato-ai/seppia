#pragma once

#include "core/math.h"
#include "core/os.h"
#include "cuda/buffer.h"
#include "cuda/dma.h"
#include "cuda/heap.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "kernels/moe/cache.h"
#include "mem/plan.h"
#include "moe/cache_plan.h"
#include "seppia/engine.h"
#include "seppia/function_ref.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::moe {

class Spill;

struct CacheView {
    std::vector<mem::CacheLayer> layers;
    std::vector<int> live;
    std::vector<PlaneSpec> planes;
    std::vector<cuda::Heap*> heaps;
};

struct Plane {
    cuda::Heap heap;
    std::size_t stride_bytes = 0;
    std::size_t chunk_bytes = 0;
    int fetch_scratch_slots = 0;
    int max_slots = 0;
    std::size_t layer_index = 0;

    PlaneSpec spec() const noexcept {
        return PlaneSpec{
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

struct Cache {
    Cache() = default;
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    std::vector<Plane> planes;
    std::vector<mem::CacheLayer> layers;
    std::vector<kernels::moe::cache::Table*> tables;
    std::vector<int> layer_live_slots;
    int max_slots = 0;
    int live_slots = 0;
    int floor_slots = 0;
    Spill* spill = nullptr;
    bool partial = false;

    bool has_planes() const noexcept { return !planes.empty(); }
    bool has_reclaimable_elastic_planes() const noexcept {
        if (spill != nullptr || planes.empty() || layers.empty()) return false;
        for (const Plane& plane : planes) {
            if (plane.heap.is_fallback()) continue;
            if (plane.layer_index < layers.size() &&
                layers[plane.layer_index].max_slots > layers[plane.layer_index].floor_slots) {
                return true;
            }
        }
        return false;
    }
    bool can_become_direct() const noexcept;
    std::size_t bytes_to_full_direct() const;
    bool is_degraded() const noexcept {
        if (!has_planes()) return false;
        if (partial) return true;
        if (layer_live_slots.size() == layers.size() && !layers.empty()) {
            for (std::size_t i = 0; i < layer_live_slots.size(); ++i) {
                if (layer_live_slots[i] < layers[i].effective_restore_target()) return true;
            }
            return false;
        }
        return live_slots < max_slots;
    }

    std::size_t add_layer(int id, int experts, int slots, int fetch, int floor, bool elastic,
                          weights::Expert& weights, kernels::moe::cache::Table& table,
                          std::span<const cuda::PinnedHost> pinned, cuda::Heap& storage,
                          Stream stream);
    void bind_spill(Spill& owner);
    int direct_experts() const noexcept;
    void report(std::span<mem::LayerExpertPlan> placement) const;
    void fill(int device, Stream stream,
              FunctionRef<void(bool, bool)> bind_dispatch = {}, bool allow_direct = true);
    void finalize_floor_slots();
    std::vector<PlaneSpec> plane_specs() const;
    CacheView cache_view();
    void commit_slots(std::span<const int> counts, Stream stream,
                      FunctionRef<void(bool, bool)> bind_dispatch = {});

    std::size_t lent_bytes() const noexcept { return lent_bytes_; }
    std::size_t live_vram_bytes() const noexcept { return mapped_bytes(); }
    std::size_t live_reclaimable_bytes() const noexcept;
    std::size_t lend_vram(std::size_t target_lent_bytes, Stream stream,
                          cuda::VmmReservoir* reservoir = nullptr,
                          FunctionRef<void(bool, bool)> bind_dispatch = {});
    void restore_vram(std::size_t target_lent_bytes, Stream stream,
                      FunctionRef<void(bool, bool)> bind_dispatch = {});
    void restore_vram(Stream stream, FunctionRef<void(bool, bool)> bind_dispatch = {}) {
        restore_vram(0, stream, bind_dispatch);
    }
    CacheSummary published_summary() const noexcept;
    CacheSnapshot published_snapshot() const noexcept;

  private:
    struct FillPass {
        std::vector<int> counts;
        bool ready_for_direct = false;
        bool partial = false;
        int kept_min = 0;
        int req_min = 0;
    };
    bool fill_prepare(int device, Stream stream);
    FillPass fill_pass(int device, Stream stream, bool remap_only);
    void fill_verify_device(int device, Stream stream);
    void fill_rollback_direct(int device, Stream stream);
    void fill_finalize_counts(std::span<const int> counts, bool partial, int kept_min, int req_min);

    std::size_t mapped_bytes() const noexcept;
    void sync_slot_summary() noexcept;

    std::size_t initial_vmm_bytes_ = 0;
    std::size_t lent_bytes_ = 0;
    bool direct_dispatch_ready_ = false;
    mutable std::mutex summary_mu_;
    CacheSummary published_summary_{};
    CacheSnapshot published_snapshot_{};
};

std::vector<int> restore_vmm(const CacheView& view, int device,
                                 cuda::VmmReservoir* reservoir, Stream stream);

CacheSummary summarize_cache(const Cache& cache, const Spill* spill) noexcept;
SpillStats summarize_spill_stats(const Cache& cache, const Spill* spill,
                                 const mem::MemoryPlan& plan) noexcept;
void report_cache_stats(std::string_view tag,
                        std::span<const kernels::moe::cache::Stats* const> stat_ptrs,
                        Stream stream) noexcept;

template <typename Layers>
void report_cache_stats(std::string_view tag, const Layers& layers, Stream stream) noexcept {
    std::vector<const kernels::moe::cache::Stats*> stat_ptrs;
    stat_ptrs.reserve(layers.size());
    for (const auto& layer : layers) {
        if (layer.moe.cache.is_backed()) stat_ptrs.push_back(layer.moe.cache.stats);
    }
    report_cache_stats(tag, std::span<const kernels::moe::cache::Stats* const>(stat_ptrs), stream);
}

struct ExpertPlaneSpec {
    std::size_t stride_bytes = 0;
    const std::byte* host_src = nullptr;
    const os::MappedFile* nvme_file = nullptr;
    std::size_t nvme_offset_bytes = 0;
    const os::MappedFile* nvme_file_hi = nullptr;
    std::size_t nvme_offset_hi_bytes = 0;
};

struct ExpertFetchItem {
    int expert_id = 0;
    int phys_slot = 0;
};

struct ExpertLayerSpec {
    int layer = 0;
    int experts = 0;
    int fetch_scratch_slots = 0;
    int lru_slots = 0;
    int peer_device_id = -1;
    int peer_vram_slots = 0;
    int ram_slots = 0;
    int nvme_slots = 0;
    bool supports_p2p = false;
    std::array<ExpertPlaneSpec, kernels::moe::cache::k_max_planes> planes{};
    int plane_count = 0;
};

struct ExpertSwapJob {
    int layer = 0;
    int plane = 0;
    int promote_expert = 0;
    int demote_expert = 0;
    int dst_slot = 0;
};

struct LentVmmBatch {
    struct Entry {
        std::size_t layer_index = 0;
        int plane_index = 0;
        std::vector<cuda::VmmChunk> chunks;
    };
    std::vector<Entry> entries;
    std::size_t total_bytes = 0;
};

class ExpertTier {
  public:
    ExpertTier() = default;
    ~ExpertTier() noexcept;

    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;

    void init(int primary_device_id, std::span<const ExpertLayerSpec> layers,
              std::size_t ram_budget_bytes, uint64_t model_hash, Stream compute_stream);

    bool supports_in_graph_fill() const noexcept { return supports_in_graph_fill_; }
    int primary_device_id() const noexcept { return primary_device_id_; }
    std::size_t layer_count() const noexcept { return layers_.size(); }
    int live_slots(std::size_t layer_index) const noexcept;
    int max_lru_slots(std::size_t layer_index) const noexcept;
    int fetch_scratch_slots(std::size_t layer_index) const noexcept;
    const kernels::moe::cache::Table& table(std::size_t layer_index) const;
    kernels::moe::cache::Table& table(std::size_t layer_index);
    ExpertTierSchedule& schedule() noexcept { return schedule_; }
    const ExpertTierSchedule& schedule() const noexcept { return schedule_; }
    Stream copy_stream() const noexcept { return copy_stream_.get(); }

    void fetch_nvme_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                   int phys_slot, Stream compute_stream);
    void fetch_nvme_experts_batch(std::size_t layer_index, std::span<const ExpertFetchItem> items,
                                  Stream compute_stream);
    void resolve_and_fetch_nvme(std::size_t layer_index, std::span<const int32_t> expert_ids,
                                std::span<int32_t> out_slots, Stream compute_stream);
    void seed_lru_experts(std::size_t layer_index, std::span<const int32_t> preferred_experts,
                          Stream compute_stream);
    void seed_ram_from_nvme(std::size_t layer_index, std::span<const int32_t> ram_experts);
    void* plane_gpu_base(std::size_t layer_index, int plane_index) const noexcept;
    void fetch_peer_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                   int phys_slot, Stream compute_stream);

    bool start_async_swap(const ExpertSwapJob& job, Stream compute_stream);
    SwapState step_async_swap(Stream compute_stream);
    void unwind_active_swap(Stream compute_stream) noexcept;

    LentVmmBatch release_vmm_chunks(std::size_t max_detach_bytes, Stream compute_stream);
    bool reclaim_vmm_chunks(LentVmmBatch&& batch, Stream compute_stream);
    bool set_cache_slots(int target_live_slots, Stream compute_stream);

    void release() noexcept;

  private:
    struct PlaneRuntime {
        std::size_t stride_bytes = 0;
        std::size_t vmm_chunk_bytes = 0;
        cuda::Heap vmm_heap;
        cuda::DeviceBuffer fallback_buf;
        cuda::DeviceBuffer peer_buf;
        cuda::PinnedHost ram_pinned;
        const std::byte* external_host_src = nullptr;
        const os::MappedFile* nvme_file = nullptr;
        std::size_t nvme_offset_bytes = 0;
        const os::MappedFile* nvme_file_hi = nullptr;
        std::size_t nvme_offset_hi_bytes = 0;
        int peer_device_id = -1;
        bool supports_p2p = false;

        std::byte* gpu_dst_base() const noexcept {
            if (vmm_heap.base() != nullptr) return static_cast<std::byte*>(vmm_heap.base());
            return static_cast<std::byte*>(fallback_buf.data());
        }
    };

    struct LayerRuntime {
        int layer = 0;
        int experts = 0;
        int fetch_scratch_slots = 0;
        int max_lru_slots = 0;
        int live_lru_slots = 0;
        int ram_slots = 0;
        int nvme_slots = 0;
        int peer_device_id = -1;
        int peer_vram_slots = 0;
        cuda::DeviceBuffer table_buf;
        kernels::moe::cache::Table table{};
        std::array<PlaneRuntime, kernels::moe::cache::k_max_planes> planes{};
        int plane_count = 0;
        std::vector<int32_t> host_expert_to_slot;
        std::vector<int32_t> host_slot_to_expert;
        std::vector<uint64_t> host_slot_stamp;
        uint64_t host_lru_clock = 0;
        std::vector<int32_t> ram_expert_to_slot;
    };

    enum class PlaneSourceKind : uint8_t {
        none,
        external_host,
        nvme_file,
        ram_pinned,
        peer_vram,
    };

    void ensure_nvme_staging(std::size_t min_bytes);
    std::byte* nvme_stage_buffer(std::size_t min_bytes);
    const std::byte* stage_nvme_expert(const PlaneRuntime& pr, int expert_id);
    PlaneSourceKind pick_promote_source(const LayerRuntime& lr, const PlaneRuntime& pr,
                                        int expert_id) const noexcept;
    void drain_streams_noexcept(Stream compute_stream) noexcept;
    void sync_layer_live_slots(LayerRuntime& lr, int next_live, Stream compute_stream);

    int primary_device_id_ = 0;
    bool supports_in_graph_fill_ = true;
    bool non_p2p_noted_ = false;

    cuda::OwnedStream copy_stream_;
    cuda::Event compute_done_ev_;
    cuda::Event copy_done_ev_;
    cuda::DmaBatch dma_batch_;
    cuda::DeviceBuffer swap_stage_dev_;
    ExpertTierSchedule schedule_;

    cuda::PinnedHost nvme_stage_pinned_;
    os::AlignedBuffer nvme_stage_fallback_;
    std::size_t nvme_stage_align_bytes_ = 4096;
    std::size_t nvme_stage_fallback_align_bytes_ = 0;
    bool nvme_stage_in_flight_ = false;

    std::vector<LayerRuntime> layers_;
    std::optional<ExpertSwapJob> active_swap_;
};

}  // namespace seppia::moe

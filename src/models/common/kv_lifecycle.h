#pragma once

#include "cuda/buffer.h"
#include "cuda/dma.h"
#include "cuda/heap.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "kernels/attn/attn.h"
#include "models/common/elastic.h"
#include "models/common/kv_resident.h"
#include "models/common/model.h"
#include "models/common/sampler.h"
#include "models/common/spill_moe.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::draft {
class Drafter;
}

namespace seppia::model {

struct ElasticKvArgs {
    MoeCache* moe_cache = nullptr;
    models::SpillMoe* spill_moe = nullptr;
    models::Model* model = nullptr;
    draft::Drafter* drafter = nullptr;
    Stream stream = nullptr;
    std::span<const Stream> aux_sync_streams{};
    std::size_t vram_floor_bytes = 0;
    std::optional<std::size_t> retry_vram_floor_bytes = std::nullopt;
    std::size_t elastic_headroom_bytes = 0;
    bool is_wddm = false;
    const char* log_prefix = "kv";
};
static_assert(!std::is_polymorphic_v<ElasticKvArgs>);

struct PagedKv {
    kv::Format format = kv::Format::bf16;
    int page_tokens = kernels::attn::k_kv_page_tokens;
    int num_layers = 0;
    int max_ctx = 0;
    int init_mapped_ctx = 0;
    int mapped_ctx = 0;
    int max_pages = 0;
    int init_mapped_pages = 0;
    int mapped_pages = 0;
    std::uint32_t generation = 0;

    std::size_t k_page_bytes = 0;
    std::size_t v_page_bytes = 0;
    std::size_t aux_page_bytes = 0;
    std::size_t index_page_bytes = 0;

    cuda::VmmReservoir reservoir;
    std::vector<cuda::Heap> k_heaps;
    std::vector<cuda::Heap> v_heaps;
    std::vector<cuda::Heap> aux_heaps;
    std::vector<cuda::Heap> index_heaps;

    std::vector<void*> k_ptrs;
    std::vector<void*> v_ptrs;
    std::vector<void*> aux_ptrs;
    std::vector<void*> index_ptrs;

    std::vector<void*> k_sink_ptrs;
    std::vector<void*> v_sink_ptrs;
    std::vector<void*> k_win_ptrs;
    std::vector<void*> v_win_ptrs;
    std::size_t sink_slot_stride_bytes = 0;
    std::size_t win_slot_stride_bytes = 0;

    KvResident resident;

    std::vector<KvVmmPlane> collect_vmm_planes() const;
    bool is_moe_degraded(const ElasticKvArgs& args) const noexcept;

    ElasticVmmResult grow_pages(int target_pages, int min_target_pages, const ElasticKvArgs& args);
    ElasticVmmResult shrink_pages(int target_pages, bool release_to_driver,
                                  const ElasticKvArgs& args);
    void clamp_max_ctx(int new_max_ctx_tokens) noexcept;

    void copy_kv_pages(std::span<const std::int32_t> dst_pages,
                       std::span<const std::int32_t> src_pages, Stream stream);
    void describe_kv_segments(std::span<const std::int32_t> page_ids,
                              std::optional<int> phys_seal_slot, cuda::PackPlan& plan) const;
    void reset_seal_slot(int phys_slot_id, Stream stream) const;
    void copy_seal_slot(int dst_phys_slot, int src_phys_slot, Stream stream) const;
    models::KvMemoryStats kv_memory_stats(std::size_t extra_committed_bytes = 0,
                                          std::size_t extra_reserved_bytes = 0) const noexcept;

    void invalidate_kv_pages(std::span<const std::int32_t> page_ids, Stream stream);
    std::size_t host_kv_pages_bytes(std::span<const std::int32_t> page_ids) const;
    void pack_host_kv_pages(std::span<const std::int32_t> page_ids, std::size_t offset_bytes,
                            std::size_t len_bytes, std::byte* dst) const;
    void unpack_host_kv_pages(std::span<const std::int32_t> page_ids, std::size_t offset_bytes,
                              std::size_t len_bytes, const std::byte* src, Stream stream);
    models::KvResidentRuntimeStats kv_resident_stats() const noexcept;
};
static_assert(!std::is_polymorphic_v<PagedKv>);

struct KvSlots {
    int max_slots = 0;
    int checkpoint_slots = 0;
    int max_pages_per_slot = 0;
    std::int32_t* dev_block_tables = nullptr;
    std::vector<std::vector<std::int32_t>> host_slot_pages;
    std::vector<int> host_slot_pos;

    KvSlots() = default;
    ~KvSlots() noexcept;
    KvSlots(const KvSlots&) = delete;
    KvSlots& operator=(const KvSlots&) = delete;
    KvSlots(KvSlots&& other) noexcept;
    KvSlots& operator=(KvSlots&& other) noexcept;

    void init(int max_slots_in, int checkpoint_slots_in, int max_pages_per_slot_in,
              std::int32_t* dev_block_tables_in);
    void set_slot_pages(std::int32_t slot_id, std::span<const std::int32_t> page_ids,
                        Stream stream);
    void record_page(int slot_id, int logical_page, int phys_page);
    void clear_slot(std::int32_t slot_id) noexcept;
    void copy_slot_meta(int dst_slot, int src_slot) noexcept;
    int resolve_phys_slot(models::SlotRef ref) const;
    void drain_uploads() noexcept;

  private:
    bool ensure_staging_capacity(int min_pages);

    cuda::PinnedHost staging_buf_;
    std::array<std::int32_t*, 2> staging_ring_{nullptr, nullptr};
    int staging_cap_ = 0;
    int ring_slot_ = 0;
    std::array<cuda::Event, 2> h2d_done_;
    std::array<bool, 2> h2d_in_flight_{false, false};
};
static_assert(!std::is_polymorphic_v<KvSlots>);

template <class FlushDeferredFn, class FamilyResetFn>
void reset_slot_lifecycle(PagedKv* kv, KvSlots& slots, models::Sampler& sampler,
                          std::int32_t slot_id, Stream stream, FlushDeferredFn&& flush_deferred,
                          FamilyResetFn&& family_reset) {
    flush_deferred(stream);
    if (slot_id < 0 || slot_id >= slots.max_slots + slots.checkpoint_slots) return;
    if (kv != nullptr) kv->reset_seal_slot(slot_id, stream);
    family_reset(slot_id, stream);
    slots.clear_slot(slot_id);
    if (slot_id < slots.max_slots && sampler.is_initialized()) {
        sampler.reset_slot(slot_id, stream);
    }
}

template <class FlushDeferredFn, class FamilyResetFn>
void reset_slot_lifecycle(PagedKv& kv, KvSlots& slots, models::Sampler& sampler,
                          std::int32_t slot_id, Stream stream, FlushDeferredFn&& flush_deferred,
                          FamilyResetFn&& family_reset) {
    reset_slot_lifecycle(&kv, slots, sampler, slot_id, stream,
                         std::forward<FlushDeferredFn>(flush_deferred),
                         std::forward<FamilyResetFn>(family_reset));
}

template <class FlushDeferredFn, class ClearCachesFn>
bool sleep_heap_to_ram(cuda::Heap& weight_heap, std::size_t ram_floor_bytes, Stream stream,
                       FlushDeferredFn&& flush_deferred, ClearCachesFn&& clear_caches) {
    flush_deferred(stream);
    clear_caches();
    if (!weight_heap.can_park_to_host()) return false;
    return weight_heap.park_to_host(stream, ram_floor_bytes);
}

bool wake_heap_from_ram(cuda::Heap& weight_heap, Stream stream);

template <class ClearGraphsFn, class ReleaseVisionFn, class ExtraClearFn = std::nullptr_t>
void clear_runtime_caches(ClearGraphsFn&& clear_graphs, ReleaseVisionFn&& release_vision,
                          draft::Drafter* drafter, ExtraClearFn&& extra_clear = nullptr) {
    clear_graphs();
    release_vision();
    if constexpr (!std::is_same_v<std::decay_t<ExtraClearFn>, std::nullptr_t>) {
        extra_clear();
    }
    if (drafter != nullptr) drafter->clear_caches();
}

models::SlotSampleResult sample_slot_logits(models::Sampler& sampler, std::int32_t slot_id,
                                            int max_slots, const float* batch_logits_dev,
                                            int batch_logits_rows,
                                            const float* fallback_logits_dev, int vocab_size,
                                            const models::SlotSampling& sampling,
                                            const std::uint32_t* bitmask_host,
                                            int bitmask_stride_words, Stream stream);

models::SlotSampleResult sample_logits_row(models::Sampler& sampler, std::int32_t slot_id,
                                           int max_slots, const float* logits_dev,
                                           const float* fallback_logits_dev,
                                           std::int64_t logits_stride_elems, int vocab_size,
                                           int row_idx, const models::SlotSampling& sampling,
                                           const std::uint32_t* bitmask_host,
                                           int bitmask_stride_words, Stream stream);

void set_slot_modifiers(models::Sampler& sampler, std::int32_t slot_id, const Sampling& sampling,
                        std::span<const std::int32_t> history_tokens, Stream stream);

void copy_logits_to_host(const float* logits_dev, std::span<float> out_host, int min_vocab_size,
                         Stream stream);

}  // namespace seppia::model

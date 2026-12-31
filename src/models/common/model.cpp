#include "models/common/model.h"

#include "core/check.h"
#include "cuda/arena.h"
#include "cuda/check.h"
#include "cuda/graph_cache.h"
#include "cuda/heap.h"
#include "models/common/kv_resident.h"
#include "moe/cache.h"
#include "moe/spill.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace seppia::models {

void MoeTier::refresh_stats() noexcept {
    has_remapped_experts_.store(cache != nullptr && cache->has_planes() && !direct_experts,
                                std::memory_order_release);
    if (cache == nullptr && spill == nullptr) return;
    moe::CacheSummary summary{};
    SpillStats spill_st{};
    if (cache != nullptr) {
        summary = moe::summarize_cache(*cache, spill);
        if (plan != nullptr) {
            spill_st = moe::summarize_spill_stats(*cache, spill, *plan);
        }
    }
    set_cached_stats(summary, spill_st);
}

void MoeTier::bind_expert_dispatch(bool direct, bool trim_inactive, bool will_rewarm) {
    direct_experts = direct;
    if (graphs != nullptr) {
        if (trim_inactive) {
            graphs->trim_where(
                [direct](const cuda::GraphCacheEntry<nn::StepKey>& entry) {
                    return entry.key.direct_experts != direct;
                },
                stream);
        }
        if (!will_rewarm) {
            const std::uint8_t partition =
                nn::graph_key_partition(nn::StepKey{.direct_experts = direct});
            const bool has_mode_graphs = graphs->any_of(
                [direct](const cuda::GraphCacheEntry<nn::StepKey>& entry) {
                    return entry.key.direct_experts == direct;
                });
            if (graphs->is_partition_sealed(partition) && !has_mode_graphs) {
                graphs->unseal_partition(partition);
                perf::state().note(
                    "graph_cache_unsealed_dispatch_flip",
                    direct ? "unsealed direct expert graph partition after eviction"
                           : "unsealed remapped expert graph partition after eviction");
            }
        }
    }
    refresh_stats();
}

std::vector<mem::Backing> Model::working_arenas() const {
    std::vector<mem::Backing> out;
    out.reserve(working_arena_count_);
    for (uint8_t i = 0; i < working_arena_count_; ++i) {
        const cuda::Arena* a = working_arenas_[i];
        if (a == nullptr) continue;
        void* const ptr = a->data();
        const std::size_t bytes = a->capacity_bytes();
        if (ptr != nullptr && bytes > 0) {
            out.push_back(mem::Backing{ptr, bytes});
        }
    }
    return out;
}

void Model::download_logits(const float* logits_dev, std::span<float> out_host) const {
    if (out_host.empty()) return;
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(std::max(0, info_.vocab_size)),
                 "models::Model::download_logits: invalid logits buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, info_.stream));
    cuda::sync_download(info_.stream);
}

bool Model::can_sleep_to_ram() const noexcept {
    return weight_heap_ != nullptr && weight_heap_->can_park_to_host();
}

bool Model::sleep_to_ram(std::size_t ram_floor_bytes) {
    if (weight_heap_ == nullptr || !weight_heap_->can_park_to_host()) return false;
    clear_caches(false);
    cuda::sync_setup(info_.stream);
    return weight_heap_->park_to_host(info_.stream, ram_floor_bytes);
}

bool Model::wake_from_ram() {
    if (weight_heap_ == nullptr) return false;
    if (!weight_heap_->is_parked()) return true;
    const bool ok = weight_heap_->restore_from_host(info_.stream);
    if (ok) {
        invalidate_graphs();
        cuda::sync_setup(info_.stream);
    }
    return ok;
}

std::size_t Model::host_kv_pages_bytes(std::span<const int32_t> page_ids) const {
    return (kv_resident_ != nullptr && kv_resident_->is_active())
               ? kv_resident_->host_pages_bytes(page_ids)
               : 0u;
}

void Model::pack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                               std::size_t len_bytes, std::byte* dst) const {
    if (kv_resident_ != nullptr && kv_resident_->is_active()) {
        kv_resident_->pack_host_pages(page_ids, offset_bytes, len_bytes, dst);
    }
}

void Model::unpack_host_kv_pages(std::span<const int32_t> page_ids, std::size_t offset_bytes,
                                 std::size_t len_bytes, const std::byte* src) {
    if (kv_resident_ != nullptr && kv_resident_->is_active()) {
        kv_resident_->unpack_host_pages(page_ids, offset_bytes, len_bytes, src, info_.stream);
    }
}

KvResidentStats Model::kv_resident_stats() const noexcept {
    return (kv_resident_ != nullptr && kv_resident_->is_active()) ? kv_resident_->cached_stats()
                                                                   : KvResidentStats{};
}

}  // namespace seppia::models

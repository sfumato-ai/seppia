#pragma once

#include "seppia/memory_cost.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models {

inline constexpr int k_kv_resident_slab_pages = vram::k_kv_resident_slab_pages;
inline constexpr std::size_t k_kv_resident_plane_align_bytes =
    vram::k_kv_resident_plane_align_bytes;

struct KvResidentPlaneSpec {
    std::size_t k_page_stride_bytes = 0;
    std::size_t v_page_stride_bytes = 0;
    std::size_t aux_page_stride_bytes = 0;
    int sparse_block_tokens = 0;
};
static_assert(std::is_trivially_copyable_v<KvResidentPlaneSpec>);

struct KvResidentLayerLayout {
    std::size_t k_page_stride_bytes = 0;
    std::size_t v_page_stride_bytes = 0;
    std::size_t aux_page_stride_bytes = 0;
    std::size_t k_slab_offset_bytes = 0;
    std::size_t v_slab_offset_bytes = 0;
    std::size_t aux_slab_offset_bytes = 0;
    int sparse_block_tokens = 0;

    constexpr std::size_t page_bytes() const noexcept {
        return k_page_stride_bytes + v_page_stride_bytes + aux_page_stride_bytes;
    }
};
static_assert(std::is_trivially_copyable_v<KvResidentLayerLayout>);

struct KvSlabLayout {
    int slab_pages = k_kv_resident_slab_pages;
    int max_pages = 0;
    int max_slabs = 0;
    std::size_t slab_bytes = 0;
    std::vector<KvResidentLayerLayout> layers;
};

enum class KvPlaneKind : std::uint8_t { k, v, aux };

struct KvPageOffset {
    int slab_index = 0;
    std::size_t byte_offset = 0;
};
static_assert(std::is_trivially_copyable_v<KvPageOffset>);

struct KvResidentStats {
    bool is_active = false;
    int resident_pages = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    double hit_pct = 0.0;
};
static_assert(std::is_trivially_copyable_v<KvResidentStats>);

KvSlabLayout plan_kv_slabs(int max_pages, std::span<const KvResidentPlaneSpec> planes,
                           int slab_pages = k_kv_resident_slab_pages,
                           std::size_t plane_align_bytes = k_kv_resident_plane_align_bytes);

KvPageOffset kv_page_offset(const KvSlabLayout& layout, int layer, int hpid, KvPlaneKind kind);

int needed_kv_slabs(const KvSlabLayout& layout, int current_slabs, int target_pages);

}  // namespace seppia::models

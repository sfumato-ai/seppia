#pragma once

#include "seppia/memory_cost.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::model {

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

struct KvMirrorLayout {
    int slab_pages = k_kv_resident_slab_pages;
    int max_pages = 0;
    int max_slabs = 0;
    std::size_t slab_bytes = 0;
    std::vector<KvResidentLayerLayout> layers;
};

struct KvSlab {
    std::byte* host_ptr = nullptr;
    std::uint64_t device_addr = 0;
    std::size_t bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvSlab>);

struct KvSlabGrowPlan {
    int start_slab = 0;
    int new_slabs = 0;
    std::size_t slab_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<KvSlabGrowPlan>);

KvMirrorLayout plan_kv_mirror_layout(
    int max_pages, std::span<const KvResidentPlaneSpec> planes,
    int slab_pages = k_kv_resident_slab_pages,
    std::size_t plane_align_bytes = k_kv_resident_plane_align_bytes);

class KvMirror {
  public:
    KvMirror() = default;
    KvMirror(int max_pages, std::span<const KvResidentPlaneSpec> planes,
             int slab_pages = k_kv_resident_slab_pages,
             std::size_t plane_align_bytes = k_kv_resident_plane_align_bytes);
    ~KvMirror() noexcept = default;

    KvMirror(const KvMirror&) = delete;
    KvMirror& operator=(const KvMirror&) = delete;
    KvMirror(KvMirror&& other) noexcept;
    KvMirror& operator=(KvMirror&& other) noexcept;

    [[nodiscard]] KvSlabGrowPlan admit_grow(int target_pages);
    void commit_grow(std::span<const KvSlab> added);
    void rollback_grow() noexcept;
    void reset() noexcept;

    int slab_pages() const noexcept { return layout_.slab_pages; }
    int max_pages() const noexcept { return layout_.max_pages; }
    int max_slabs() const noexcept { return layout_.max_slabs; }
    std::size_t slab_bytes() const noexcept { return layout_.slab_bytes; }
    const KvResidentLayerLayout& layer_layout(int layer) const;

    int slab_index(int hpid) const noexcept { return hpid / layout_.slab_pages; }
    int page_in_slab(int hpid) const noexcept { return hpid % layout_.slab_pages; }

    int slab_count() const noexcept;
    int mapped_pages() const noexcept;
    std::size_t total_pinned_bytes() const noexcept;
    std::vector<std::uint64_t> device_addrs_snapshot() const;

    std::byte* host_k_ptr(int layer, int hpid) const;
    std::byte* host_v_ptr(int layer, int hpid) const;
    std::byte* host_aux_ptr(int layer, int hpid) const;

  private:
    enum class PlaneKind : std::uint8_t { k, v, aux };

    struct SyncState {
        std::mutex mu;
        std::condition_variable cv;
        bool growing = false;
    };

    std::byte* host_plane_ptr(int layer, int hpid, PlaneKind kind) const;

    KvMirrorLayout layout_{};
    std::unique_ptr<SyncState> sync_ = std::make_unique<SyncState>();
    std::vector<KvSlab> slabs_;
    std::vector<std::uint64_t> device_addrs_;
};

}  // namespace seppia::model

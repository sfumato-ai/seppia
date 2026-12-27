#pragma once

#include "seppia/memory_cost.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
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
static_assert(!std::is_polymorphic_v<KvResidentPlaneSpec>);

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
static_assert(!std::is_polymorphic_v<KvResidentLayerLayout>);

struct KvResidentMirrorConfig {
    int slab_pages = k_kv_resident_slab_pages;
    int max_pages = 0;
    std::size_t plane_align_bytes = k_kv_resident_plane_align_bytes;
};
static_assert(std::is_trivially_copyable_v<KvResidentMirrorConfig>);
static_assert(!std::is_polymorphic_v<KvResidentMirrorConfig>);

struct KvResidentMirrorLayout {
    int slab_pages = k_kv_resident_slab_pages;
    int max_pages = 0;
    int max_slabs = 0;
    std::size_t slab_bytes = 0;
    std::vector<KvResidentLayerLayout> layers;
};

struct KvResidentPinGrant {
    std::size_t bytes = 0;
    std::uint64_t token = 0;
    bool active = false;
};
static_assert(std::is_trivially_copyable_v<KvResidentPinGrant>);
static_assert(!std::is_polymorphic_v<KvResidentPinGrant>);

struct KvResidentSlab {
    std::byte* host_ptr = nullptr;
    std::uint64_t device_addr = 0;
    std::size_t bytes = 0;
    KvResidentPinGrant grant{};
};
static_assert(std::is_trivially_copyable_v<KvResidentSlab>);
static_assert(!std::is_polymorphic_v<KvResidentSlab>);

struct KvResidentSlabOps {
    std::function<KvResidentPinGrant(std::size_t)> reserve_pin;
    std::function<void(KvResidentPinGrant)> release_pin;
    std::function<KvResidentSlab(std::size_t)> alloc_slab;
    std::function<void(KvResidentSlab&)> free_slab;
    std::function<void(int, std::span<const std::uint64_t>, Stream)> publish_device_addrs;
};

KvResidentMirrorLayout compute_kv_resident_layout(const KvResidentMirrorConfig& config,
                                                  std::span<const KvResidentPlaneSpec> planes);

class KvResidentMirrorCore {
  public:
    KvResidentMirrorCore() = default;
    KvResidentMirrorCore(const KvResidentMirrorConfig& config,
                         std::span<const KvResidentPlaneSpec> planes, KvResidentSlabOps ops);
    ~KvResidentMirrorCore() noexcept;

    KvResidentMirrorCore(const KvResidentMirrorCore&) = delete;
    KvResidentMirrorCore& operator=(const KvResidentMirrorCore&) = delete;
    KvResidentMirrorCore(KvResidentMirrorCore&& other) noexcept;
    KvResidentMirrorCore& operator=(KvResidentMirrorCore&& other) noexcept;

    int ensure_pages(int target_pages, Stream stream = nullptr);
    void reset() noexcept;

    int slab_pages() const noexcept { return layout_.slab_pages; }
    int max_pages() const noexcept { return layout_.max_pages; }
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

    std::byte* host_plane_ptr(int layer, int hpid, PlaneKind kind) const;
    void release_slab_noexcept(KvResidentSlab& slab) noexcept;

    KvResidentMirrorLayout layout_{};
    KvResidentSlabOps ops_{};
    std::unique_ptr<std::mutex> mu_ = std::make_unique<std::mutex>();
    std::vector<KvResidentSlab> slabs_;
    std::vector<std::uint64_t> device_addrs_;
};

}  // namespace seppia::model

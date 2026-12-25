#pragma once

#include "core/memory.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace seppia::cuda {

struct VmmChunk {
    unsigned long long handle = 0;
    std::size_t bytes = 0;
    int device = 0;

    VmmChunk() noexcept = default;
    VmmChunk(std::size_t size, int device);
    ~VmmChunk() noexcept;

    VmmChunk(const VmmChunk&) = delete;
    VmmChunk& operator=(const VmmChunk&) = delete;
    VmmChunk(VmmChunk&& other) noexcept
        : handle(std::exchange(other.handle, 0)),
          bytes(std::exchange(other.bytes, 0)),
          device(std::exchange(other.device, 0)),
          address_(std::exchange(other.address_, 0)),
          grant_(std::move(other.grant_)) {}
    VmmChunk& operator=(VmmChunk&& other) noexcept;

    void reset() noexcept;
    explicit operator bool() const noexcept { return handle != 0; }

  private:
    friend class Heap;
    void map_only(std::uintptr_t address);
    void unmap();
    void drop();
    void release();

    std::uintptr_t address_ = 0;
    admission::Ledger::Grant grant_;
};

inline constexpr std::size_t k_wddm_max_grow_chunk_bytes = std::size_t{2} << 20;
inline constexpr std::size_t k_wddm_static_grow_chunk_bytes = std::size_t{32} << 20;

constexpr std::size_t choose_vmm_grow_step_bytes(std::size_t remain_bytes, std::size_t chunk_bytes,
                                                 std::size_t granularity_bytes, bool is_wddm,
                                                 bool is_elastic = true) noexcept {
    if (granularity_bytes == 0 || remain_bytes == 0) return 0;
    std::size_t step = granularity_bytes;
    if (chunk_bytes > 0) {
        const std::size_t capped = chunk_bytes < remain_bytes ? chunk_bytes : remain_bytes;
        const std::size_t rem = capped % granularity_bytes;
        if (rem == 0) {
            step = capped;
        } else if (capped > std::numeric_limits<std::size_t>::max() - (granularity_bytes - rem)) {
            step = remain_bytes;
        } else {
            step = capped + (granularity_bytes - rem);
        }
    }
    if (is_wddm) {
        const std::size_t raw_cap =
            is_elastic ? k_wddm_max_grow_chunk_bytes : k_wddm_static_grow_chunk_bytes;
        const std::size_t wddm_cap =
            raw_cap >= granularity_bytes ? (raw_cap / granularity_bytes) * granularity_bytes
                                         : granularity_bytes;
        if (step > wddm_cap) step = wddm_cap;
    }
    return step;
}

namespace detail {

bool is_wddm_device(int device) noexcept;
void sync_wddm_device(int device);
uint64_t wddm_sync_count() noexcept;

}  // namespace detail

std::size_t choose_default_reserve_bytes(std::size_t total_vram_bytes,
                                         std::size_t min_bytes = 0) noexcept;
std::size_t next_reserve_retry_bytes(std::size_t current_bytes, std::size_t floor_bytes,
                                     std::size_t granularity_bytes) noexcept;
std::size_t vmm_granularity_bytes(int device = -1);

inline bool vmm_supported(int device = -1) {
    return vmm_granularity_bytes(device) != 0;
}

class Heap {
  public:
    Heap() noexcept = default;
    ~Heap() noexcept;

    static Heap make_fallback() noexcept;

    Heap(const Heap&) = delete;
    Heap& operator=(const Heap&) = delete;
    Heap(Heap&& other) noexcept;
    Heap& operator=(Heap&& other) noexcept;

    void reserve(std::size_t bytes);
    void grow(std::size_t target_bytes, std::size_t chunk_bytes = 0, bool is_elastic = true);
    void shrink(std::size_t target_bytes);
    void trim();
    void release() noexcept;

    std::vector<VmmChunk> detach_tail_chunks(std::size_t min_keep_bytes,
                                             std::size_t max_detach_bytes);
    void attach_tail_chunks(std::vector<VmmChunk>& chunks, bool sync_wddm = true);
    void attach_tail_chunks(std::vector<VmmChunk>&& chunks, bool sync_wddm = true);

    void* alloc(std::size_t bytes, std::size_t align_bytes = 256);
    void* reserve_slice(std::size_t bytes, std::size_t align_bytes = 256);

    void* base() const noexcept { return reinterpret_cast<void*>(base_); }
    std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    std::span<const std::size_t> chunk_sizes() const noexcept { return chunk_bytes_; }
    std::size_t used_bytes() const noexcept { return used_bytes_; }
    std::size_t granularity_bytes() const noexcept { return granularity_bytes_; }
    int device() const noexcept { return device_; }
    bool is_fallback() const noexcept { return is_fallback_; }

    bool can_park_to_host() const noexcept;
    bool park_to_host(Stream stream, std::size_t ram_floor_bytes);
    bool restore_from_host(Stream stream);
    std::size_t parked_bytes() const noexcept { return parked_bytes_; }
    bool is_parked() const noexcept { return is_parked_; }

  private:
    struct Slab {
        DeviceBuffer storage;
        std::size_t used_bytes = 0;
    };

    explicit Heap(bool force_fallback) noexcept
        : is_fallback_(force_fallback), force_fallback_(force_fallback) {}

    void enter_fallback();
    void ensure_reserved(std::size_t min_bytes);
    void* fallback_slab_alloc(std::size_t bytes, std::size_t align_bytes);
    void* bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op);
    void unmap_from(std::size_t keep_chunks, bool sync_device = true);

    std::uintptr_t base_ = 0;
    std::size_t reserved_bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t used_bytes_ = 0;
    std::size_t granularity_bytes_ = 0;
    int device_ = 0;
    bool is_fallback_ = false;
    bool force_fallback_ = false;
    bool fallback_noted_ = false;
    std::shared_ptr<admission::Ledger::State> ledger_;
    std::vector<VmmChunk> handles_;
    std::vector<std::size_t> chunk_bytes_;
    std::vector<Slab> slabs_;
    DeviceBuffer contiguous_;
    PinnedHost parked_host_;
    std::size_t parked_bytes_ = 0;
    std::vector<std::size_t> parked_chunk_bytes_;
    bool is_parked_ = false;
};

}  // namespace seppia::cuda

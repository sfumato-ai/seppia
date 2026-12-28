#pragma once

#include "cuda/heap.h"
#include "mem/vmm_layout.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace seppia::cuda {

class VmmReservoir {
  public:
    explicit VmmReservoir(std::size_t max_bytes = 0) noexcept : max_bytes_(max_bytes) {}
    ~VmmReservoir() noexcept { clear(); }

    VmmReservoir(const VmmReservoir&) = delete;
    VmmReservoir& operator=(const VmmReservoir&) = delete;

    void deposit(std::vector<VmmChunk> chunks) noexcept;
    std::vector<VmmChunk> acquire(int device, std::size_t target_bytes,
                                  std::size_t granularity_bytes);
    std::vector<VmmChunk> take_all();
    std::size_t trim(std::size_t target_bytes = 0) noexcept;
    void clear() noexcept;

    std::size_t cached_bytes() const noexcept;
    std::size_t chunk_count() const noexcept;
    std::size_t max_bytes() const noexcept;

  private:
    void trim_locked(std::size_t target_bytes) noexcept;

    mutable std::mutex mu_;
    std::size_t max_bytes_ = 0;
    std::size_t cached_bytes_ = 0;
    std::vector<VmmChunk> pool_;
};

using KvReservoir = VmmReservoir;

void transfer_vmm(std::span<Heap* const> heaps, std::span<const VmmTarget> targets,
                  std::vector<VmmChunk>& pool);

void vmm_grow_elastic(Heap& heap, std::size_t target_bytes, VmmReservoir* reservoir = nullptr,  // dead-wiring-ok: test-hook
                      std::size_t chunk_bytes = 0);

std::size_t vmm_shrink_elastic(Heap& heap, std::size_t target_bytes, Stream drain_stream,  // dead-wiring-ok: test-hook
                               VmmReservoir* reservoir = nullptr);

std::size_t grow_vmm_plane(Heap& heap, std::size_t total_bytes, std::size_t floor_bytes,
                           bool is_elastic, std::size_t elastic_chunk_bytes = 0);

}  // namespace seppia::cuda

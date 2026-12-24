#pragma once

#include "core/math.h"
#include "seppia/tier.h"
#include "tier/slab.h"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace seppia::tier {

inline constexpr std::size_t k_host_chunk_min_bytes = std::size_t{64} << 20;
inline constexpr std::size_t k_host_chunk_max_bytes = std::size_t{256} << 20;

constexpr std::size_t choose_host_chunk_bytes(std::size_t budget_bytes,
                                              std::size_t page_bytes) noexcept {
    if (budget_bytes == 0) return 0;
    const std::size_t clamped =
        std::clamp(std::min(budget_bytes, k_host_chunk_max_bytes),
                   std::min(budget_bytes, k_host_chunk_min_bytes), k_host_chunk_max_bytes);
    if (page_bytes == 0 || !math::is_pow2(page_bytes)) return clamped;
    if (clamped > std::size_t(-1) - (page_bytes - 1)) return budget_bytes;
    return std::min(budget_bytes, math::align_up(clamped, page_bytes));
}

struct ByteSlice {
    std::byte* ptr = nullptr;
    std::size_t bytes = 0;
};

struct ChunkBuffer {
    std::byte* data = nullptr;
    std::size_t bytes = 0;
    std::shared_ptr<void> owner;

    explicit operator bool() const noexcept { return data != nullptr && bytes > 0; }
};

using AllocChunkFn =
    std::function<std::optional<ChunkBuffer>(std::size_t bytes, std::string* error_out)>;

class ChunkedSlab {
  public:
    ChunkedSlab(std::size_t budget_bytes, std::size_t chunk_bytes, AllocChunkFn alloc_chunk,
                std::size_t align_bytes = 256);

    ChunkedSlab(const ChunkedSlab&) = delete;
    ChunkedSlab& operator=(const ChunkedSlab&) = delete;

    std::optional<SlabAllocation> ensure_backing_and_alloc_locked(
        std::unique_lock<std::mutex>& lock, Entry& entry, std::size_t total_bytes,
        std::vector<SlabEvicted>* evicted_out = nullptr, uint64_t protected_id = 0,
        bool restorable = true);

    void slices_locked(std::size_t offset_bytes, std::size_t len_bytes,
                       std::vector<ByteSlice>& out) const;
    void slices_const_locked(std::size_t offset_bytes, std::size_t len_bytes,
                             std::vector<std::span<const std::byte>>& out) const;

    void copy_from_bytes_locked(std::size_t offset_bytes, std::span<const std::byte> src) const;
    void copy_to_bytes_locked(std::size_t offset_bytes, std::span<std::byte> dst) const;

    Slab& slab() noexcept { return slab_; }
    const Slab& slab() const noexcept { return slab_; }
    std::mutex& mutex() const noexcept { return mu_; }
    std::condition_variable& pin_cv() noexcept { return pin_cv_; }

    std::size_t allocated_bytes() const noexcept {  // dead-wiring-ok: test-hook
        std::lock_guard lock(mu_);
        return allocated_bytes_;
    }
    bool is_pin_clamped() const noexcept {  // dead-wiring-ok: test-hook
        std::lock_guard lock(mu_);
        return pin_clamped_;
    }

  private:
    std::size_t chunk_size_for(std::size_t chunk_index) const noexcept;

    mutable std::mutex mu_;
    std::condition_variable pin_cv_;
    Slab slab_;
    std::size_t initial_budget_bytes_ = 0;
    std::size_t chunk_bytes_ = 0;
    std::vector<ChunkBuffer> chunks_;
    std::size_t allocated_chunks_ = 0;
    std::size_t allocated_bytes_ = 0;
    bool pin_in_flight_ = false;
    bool pin_clamped_ = false;
    AllocChunkFn alloc_chunk_;
};

class ChunkedHostStore : public Store {
  public:
    ChunkedHostStore(std::size_t budget_bytes, std::size_t chunk_bytes, AllocChunkFn alloc_chunk,
                     std::unique_ptr<Store> spill_tier = nullptr, std::size_t align_bytes = 256);
    ~ChunkedHostStore() noexcept override = default;

    Kind kind() const noexcept override;
    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const override;
    std::shared_ptr<const Meta> meta(uint64_t id) const override;
    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src, Stream stream,
                                 uint64_t protected_id = 0) override;
    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override;
    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override;
    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override;
    std::optional<uint64_t> park_chunked(Entry entry, std::size_t total_bytes,
                                         const ChunkWriter& write_chunk, Stream stream,
                                         uint64_t protected_id = 0) override;
    bool restore_chunked(uint64_t id, std::size_t total_bytes, const ChunkReader& read_chunk,
                         Stream stream, CancelToken cancel = {}) override;
    void remove(uint64_t id) override;
    void clear(TierMask mask = TierMask::all) override;
    Stats stats() const override;
    std::vector<std::shared_ptr<const Meta>> list_entries() const override;
    std::size_t flush_to_disk() override;
    void drain_evicted_ids(std::vector<uint64_t>& out) override;

    std::size_t allocated_bytes() const noexcept {  // dead-wiring-ok: test-hook
        return chunks_.allocated_bytes();
    }
    bool is_pin_clamped() const noexcept {  // dead-wiring-ok: test-hook
        return chunks_.is_pin_clamped();
    }

  protected:
    virtual void wait_slot_locked(uint64_t /*id*/, Stream /*stream*/) {}
    virtual void record_slot_locked(uint64_t /*id*/, Stream /*stream*/) {}
    virtual void sync_slot_locked(uint64_t /*id*/) {}
    virtual void drain_slot_locked(uint64_t /*id*/) noexcept {}
    virtual void drain_all_slots_locked() noexcept {}
    virtual void drain_stream_noexcept(Stream /*stream*/) noexcept {}

    std::mutex& store_mutex() const noexcept { return chunks_.mutex(); }

  private:
    void drain_and_spill_locked(const std::vector<SlabEvicted>& evicted,
                                uint64_t disk_protected = 0);

    ChunkedSlab chunks_;
    std::unique_ptr<Store> spill_tier_;
    std::vector<uint64_t> evicted_ids_;
};

}  // namespace seppia::tier

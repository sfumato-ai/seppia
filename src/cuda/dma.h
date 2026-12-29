#pragma once

#include "core/dma_wave.h"
#include "seppia/types.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <span>
#include <vector>

namespace seppia::cuda {

using dma::append_coalesced_plane_segments;
using dma::Copy;
using dma::PackPlan;
using dma::Segment;
using dma::total_segment_bytes;

class SegmentCursor {
  public:
    explicit SegmentCursor(std::span<const Segment> segments) noexcept : segments_(segments) {}

    void seek(std::size_t byte_offset) noexcept;

    std::size_t next_pack_ops(void* stage_dev, std::size_t max_bytes, std::vector<Copy>& out_ops);
    std::size_t next_unpack_ops(const void* stage_dev, std::size_t chunk_bytes,
                                std::vector<Copy>& out_ops);

    std::size_t position() const noexcept { return cur_pos_; }
    bool done() const noexcept { return seg_idx_ >= segments_.size(); }

  private:
    template <bool k_pack, class StagePtr>
    std::size_t advance_ops(StagePtr stage_dev, std::size_t limit_bytes,
                            std::vector<Copy>& out_ops);

    std::span<const Segment> segments_;
    std::size_t seg_idx_ = 0;
    std::size_t seg_off_ = 0;
    std::size_t cur_pos_ = 0;
};

class DeviceAliasCache {
  public:
    static constexpr int k_max_devices = 64;

    DeviceAliasCache() noexcept { reset(); }
    DeviceAliasCache(const DeviceAliasCache&) = delete;
    DeviceAliasCache& operator=(const DeviceAliasCache&) = delete;

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& slot : state_) slot.store(-1, std::memory_order_release);
    }

    template <class CanUseHostPtrFn>
    bool needs_device_alias(int device, CanUseHostPtrFn&& query_can_use_host_ptr) noexcept {
        if (device < 0) return true;
        if (device >= k_max_devices) return query_can_use_host_ptr(device) <= 0;
        const auto idx = static_cast<std::size_t>(device);
        int8_t cached = state_[idx].load(std::memory_order_acquire);
        if (cached >= 0) return cached == 0;

        std::lock_guard<std::mutex> lock(mu_);
        cached = state_[idx].load(std::memory_order_relaxed);
        if (cached >= 0) return cached == 0;

        const int can_use = query_can_use_host_ptr(device);
        if (can_use < 0) return true;
        const int8_t stored = (can_use == 0) ? int8_t{0} : int8_t{1};
        state_[idx].store(stored, std::memory_order_release);
        return stored == 0;
    }

  private:
    std::mutex mu_;
    std::array<std::atomic<int8_t>, k_max_devices> state_{};
};

class DmaBatch {
  public:
    static constexpr std::size_t k_max_wave_ops = dma::k_max_wave_ops;

    DmaBatch() noexcept = default;
    ~DmaBatch() noexcept = default;

    DmaBatch(const DmaBatch&) = delete;
    DmaBatch& operator=(const DmaBatch&) = delete;
    DmaBatch(DmaBatch&& other) noexcept = default;
    DmaBatch& operator=(DmaBatch&& other) noexcept = default;

    void copy_async(std::span<const Copy> ops, Stream stream);

    bool is_batch_disabled() const noexcept { return batch_disabled_; }  // dead-wiring-ok: test-hook
    void force_batch_failure_for_test(bool enable) noexcept {  // dead-wiring-ok: test-hook
        force_fail_ = enable;
    }
    void force_device_alias_for_test(bool enable) noexcept {  // dead-wiring-ok: test-hook
        force_alias_ = enable;
    }

  private:
    void copy_per_op_async(std::span<const Copy> ops, Stream stream);

    bool batch_disabled_ = false;
    bool force_fail_ = false;
    bool force_alias_ = false;
};

}  // namespace seppia::cuda

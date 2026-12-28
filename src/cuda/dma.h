#pragma once

#include "core/dma_wave.h"
#include "seppia/types.h"

#include <cstddef>
#include <span>

namespace seppia::cuda {

using dma::append_coalesced_plane_segments;
using dma::DeviceSegment;
using dma::DmaCopy;
using dma::PackPlan;
using dma::SegmentCursor;
using dma::total_segment_bytes;

class DmaBatch {
  public:
    static constexpr std::size_t k_max_wave_ops = dma::k_max_wave_ops;

    DmaBatch() noexcept = default;
    ~DmaBatch() noexcept = default;

    DmaBatch(const DmaBatch&) = delete;
    DmaBatch& operator=(const DmaBatch&) = delete;
    DmaBatch(DmaBatch&& other) noexcept = default;
    DmaBatch& operator=(DmaBatch&& other) noexcept = default;

    void copy_async(std::span<const DmaCopy> ops, Stream stream);

    bool is_batch_disabled() const noexcept { return batch_disabled_; }  // dead-wiring-ok: test-hook
    void force_batch_failure_for_test(bool enable) noexcept {  // dead-wiring-ok: test-hook
        force_fail_ = enable;
    }
    void force_device_alias_for_test(bool enable) noexcept {  // dead-wiring-ok: test-hook
        force_alias_ = enable;
    }

  private:
    void copy_per_op_async(std::span<const DmaCopy> ops, Stream stream);

    bool batch_disabled_ = false;
    bool force_fail_ = false;
    bool force_alias_ = false;
};

}  // namespace seppia::cuda

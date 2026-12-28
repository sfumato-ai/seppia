#pragma once

#include "cuda/buffer.h"
#include "weights/host_table.h"

#include <cstddef>
#include <optional>
#include <string>

namespace seppia::weights {

class HostTableUvaSlices {
  public:
    HostTableUvaSlices() noexcept = default;
    ~HostTableUvaSlices() noexcept = default;

    HostTableUvaSlices(const HostTableUvaSlices&) = delete;
    HostTableUvaSlices& operator=(const HostTableUvaSlices&) = delete;
    HostTableUvaSlices(HostTableUvaSlices&& other) noexcept = default;
    HostTableUvaSlices& operator=(HostTableUvaSlices&& other) noexcept = default;

    static std::optional<HostTableUvaSlices> try_create(
        HostTable& table, std::size_t max_slice_bytes = k_default_uva_slice_bytes,
        std::size_t headroom_bytes = 0, std::string* error_out = nullptr,
        const char* perf_key = "host_pin_pageable");

    bool active() const noexcept { return view_.active(); }
    const HostTableUvaView& view() const noexcept { return view_; }
    const UvaSlicePlan& plan() const noexcept { return plan_; }
    std::size_t slice_count() const noexcept { return pinned_.slice_count(); }
    std::size_t total_bytes() const noexcept { return pinned_.total_bytes(); }

    void reset() noexcept {
        pinned_.reset();
        view_ = {};
        plan_ = {};
    }

  private:
    cuda::SlicedPinnedHost pinned_;
    HostTableUvaView view_{};
    UvaSlicePlan plan_{};
};

void cuda_host_table_stage(const HostTablePrefetchJob& job, bool after_gather);

}  // namespace seppia::weights

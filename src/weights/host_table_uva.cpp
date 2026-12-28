#include "weights/host_table_uva.h"

#include "cuda/check.h"
#include "cuda/device.h"
#include "cuda/stream.h"

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <utility>

namespace seppia::weights {

std::optional<HostTableUvaSlices> HostTableUvaSlices::try_create(
    HostTable& table, std::size_t max_slice_bytes, std::size_t headroom_bytes,
    std::string* error_out, const char* perf_key) {
    if (error_out) error_out->clear();
    if (!table.loaded() || table.total_rows() == 0 || table.row_bytes() == 0) {
        if (error_out) *error_out = "host_table_uva: table is not loaded";
        return std::nullopt;
    }
    const std::size_t total_rows = static_cast<std::size_t>(table.total_rows());
    const std::size_t row_bytes = table.row_bytes();
    const std::size_t total_bytes = table.total_bytes();
    std::size_t eff_slice_bytes = max_slice_bytes > 0 ? max_slice_bytes : k_default_uva_slice_bytes;
    UvaSlicePlan plan = plan_uva_slices(total_rows, row_bytes, eff_slice_bytes);
    while (!plan.valid && eff_slice_bytes < total_bytes) {
        eff_slice_bytes = eff_slice_bytes > (std::numeric_limits<std::size_t>::max() / 2u)
                              ? total_bytes
                              : std::min(total_bytes, eff_slice_bytes * 2u);
        plan = plan_uva_slices(total_rows, row_bytes, eff_slice_bytes);
    }
    if (!plan.valid) {
        if (error_out) *error_out = "host_table_uva: unable to plan UVA slices";
        return std::nullopt;
    }

    auto pinned = cuda::try_pin_sliced(plan.total_bytes(), plan.slice_bytes[0], headroom_bytes,
                                       error_out, perf_key);
    if (!pinned || pinned->slice_count() != plan.slice_count) {
        if (error_out && error_out->empty()) {
            *error_out = "host_table_uva: sliced pinned host allocation failed";
        }
        return std::nullopt;
    }

    std::array<std::byte*, k_max_uva_slices> dst_ptrs{};
    std::array<uint64_t, k_max_uva_slices> slice_rows{};
    std::array<HostTable::ExternalSlice, k_max_uva_slices> ext_slices{};
    HostTableUvaView view{};
    view.slice_count = static_cast<uint32_t>(plan.slice_count);
    view.row_shift = plan.row_shift;
    view.row_mask = plan.row_mask;
    view.total_rows = static_cast<uint64_t>(plan.total_rows);
    for (std::size_t s = 0; s < plan.slice_count; ++s) {
        void* dev_ptr = pinned->slice_device_ptr(s);
        if (dev_ptr == nullptr) {
            if (error_out) *error_out = "host_table_uva: null slice device pointer";
            return std::nullopt;
        }
        dst_ptrs[s] = pinned->slice_data(s);
        slice_rows[s] = static_cast<uint64_t>(plan.slice_rows[s]);
        ext_slices[s] = HostTable::ExternalSlice{pinned->slice_data(s), slice_rows[s]};
        view.slice_ptrs[s] = dev_ptr;
    }

    table.copy_all_shards_to_slices(std::span<std::byte* const>(dst_ptrs.data(), plan.slice_count),
                                    std::span<const uint64_t>(slice_rows.data(), plan.slice_count));
    table.adopt_external_slices(
        std::span<const HostTable::ExternalSlice>(ext_slices.data(), plan.slice_count));

    HostTableUvaSlices out;
    out.pinned_ = std::move(*pinned);
    out.view_ = view;
    out.plan_ = plan;
    return out;
}

void cuda_host_table_stage(const HostTablePrefetchJob& job, bool after_gather) {
    if (job.device_id < 0) return;
    cuda::DeviceGuard guard(job.device_id);
    if (!after_gather) {
        if (job.wait_host_done != nullptr && !job.wait_host_done->is_ready()) {
            cuda::sync_stage(*job.wait_host_done);
        }
        return;
    }
    if (job.copy_stream == nullptr || job.dev_dst == nullptr || job.host_dst == nullptr ||
        job.copy_bytes == 0) {
        return;
    }
    if (job.wait_dev_consumed != nullptr) job.wait_dev_consumed->wait(job.copy_stream);
    CUDA_CHECK(cudaMemcpyAsync(job.dev_dst, job.host_dst, job.copy_bytes, cudaMemcpyHostToDevice,
                               job.copy_stream));
    if (job.record_ready != nullptr) job.record_ready->record(job.copy_stream);
    if (job.record_host_done != nullptr) job.record_host_done->record(job.copy_stream);
}

}  // namespace seppia::weights

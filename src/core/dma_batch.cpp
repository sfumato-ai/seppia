#include "core/dma_batch.h"

#include "core/cuda_check.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#if CUDART_VERSION >= 13000
#include "core/dma_batch_host.h"
#endif

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::cuda {
#if CUDART_VERSION >= 13000
namespace {

int cuda_get_device(void*) noexcept {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return device;
}

int cuda_can_use_host_ptr(int device, void*) noexcept {
    int can_use = 0;
    if (cudaDeviceGetAttribute(&can_use, cudaDevAttrCanUseHostPointerForRegisteredMem, device) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return can_use != 0 ? 1 : 0;
}

DmaPtrAttrs cuda_query_ptr(const void* ptr, void*) noexcept {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        return {DmaPtrKind::unregistered, nullptr};
    }
    switch (attr.type) {
        case cudaMemoryTypeHost:
            return {DmaPtrKind::host_registered, attr.devicePointer};
        case cudaMemoryTypeDevice:
            return {DmaPtrKind::device, attr.devicePointer};
        case cudaMemoryTypeManaged:
            return {DmaPtrKind::managed, attr.devicePointer};
        case cudaMemoryTypeUnregistered:
            return {DmaPtrKind::unregistered, nullptr};
    }
    return {DmaPtrKind::unknown, nullptr};
}

DmaDeviceAliasCache& device_alias_cache() noexcept {
    static DmaDeviceAliasCache cache;
    return cache;
}

constexpr DmaAliasOps k_cuda_alias_ops{
    &cuda_get_device,
    &cuda_can_use_host_ptr,
    &cuda_query_ptr,
    nullptr,
};

}  // namespace
#endif

void DmaBatch::copy_per_op_async(std::span<const DmaCopy> ops, Stream stream) {
    for (const DmaCopy& op : ops) {
        if (op.bytes == 0) continue;
        CUDA_CHECK(cudaMemcpyAsync(op.dst, op.src, op.bytes, cudaMemcpyDefault, stream));
    }
}

void DmaBatch::copy_async(std::span<const DmaCopy> ops, Stream stream) {
    if (ops.empty()) return;
    bool has_nonzero = false;
    for (const DmaCopy& op : ops) {
        if (op.bytes == 0) continue;
        if (op.dst == nullptr || op.src == nullptr) {
            throw std::invalid_argument("cuda::DmaBatch::copy_async: null pointer");
        }
        has_nonzero = true;
    }
    if (!has_nonzero) return;

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess) {
        (void)cudaGetLastError();
        capture_status = cudaStreamCaptureStatusNone;
    }
    if (capture_status != cudaStreamCaptureStatusNone || batch_disabled_) {
        copy_per_op_async(ops, stream);
        return;
    }

#if CUDART_VERSION >= 13000
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    std::size_t attr_idx = 0;
    const bool needs_alias =
        force_alias_ || device_alias_cache().needs_device_alias(k_cuda_alias_ops);

    std::size_t offset = 0;
    while (offset < ops.size()) {
        const std::size_t wave_start = offset;
        const DmaResolvedWave wave = build_dma_wave(ops, offset, needs_alias, k_cuda_alias_ops);
        offset = wave.next_offset;
        if (wave.count == 0) break;
        if (needs_alias && (wave.saw_pageable_src || wave.saw_pageable_dst)) {
            copy_per_op_async(ops.subspan(wave_start, offset - wave_start), stream);
            continue;
        }
        cudaError_t err =
            force_fail_ ? cudaErrorNotSupported
                        : cudaMemcpyBatchAsync(wave.dsts.data(), wave.srcs.data(),
                                               wave.sizes.data(), wave.count, &attr, &attr_idx, 1,
                                               stream);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            if (!batch_disabled_) {
                batch_disabled_ = true;
                perf::state().note_engine(
                    "dma_batch_fallback",
                    "cudaMemcpyBatchAsync unavailable; latched per-op cudaMemcpyAsync");
            }
            copy_per_op_async(ops.subspan(wave_start), stream);
            return;
        }
    }
#else
    (void)force_alias_;
    copy_per_op_async(ops, stream);
#endif
}

std::size_t total_segment_bytes(std::span<const DeviceSegment> segments) noexcept {
    std::size_t total = 0;
    for (const DeviceSegment& seg : segments) total += seg.bytes;
    return total;
}

std::size_t pack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                                 void* stage_dev, std::size_t stage_bytes, std::size_t byte_offset,
                                 Stream stream) {
    const std::size_t total = total_segment_bytes(segments);
    if (stage_dev == nullptr || stage_bytes == 0 || byte_offset >= total) return 0;
    const std::size_t want = std::min(stage_bytes, total - byte_offset);

    SegmentCursor cursor(segments);
    cursor.seek(byte_offset);
    std::vector<DmaCopy> ops;
    ops.reserve(std::min<std::size_t>(segments.size(), 256u));
    const std::size_t copied = cursor.next_pack_ops(stage_dev, want, ops);
    batch.copy_async(ops, stream);
    return copied;
}

void unpack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                            const void* stage_dev, std::size_t chunk_bytes, std::size_t byte_offset,
                            Stream stream) {
    if (chunk_bytes == 0) return;
    const std::size_t total = total_segment_bytes(segments);
    if (stage_dev == nullptr || byte_offset > total || chunk_bytes > total - byte_offset) {
        throw std::invalid_argument("cuda::unpack_segments_window: invalid stage or range");
    }

    SegmentCursor cursor(segments);
    cursor.seek(byte_offset);
    std::vector<DmaCopy> ops;
    ops.reserve(std::min<std::size_t>(segments.size(), 256u));
    (void)cursor.next_unpack_ops(stage_dev, chunk_bytes, ops);
    batch.copy_async(ops, stream);
}

}  // namespace seppia::cuda

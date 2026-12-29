#include "cuda/dma.h"

#include "core/perf.h"
#include "cuda/check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace seppia::cuda {

void SegmentCursor::seek(std::size_t byte_offset) noexcept {
    seg_idx_ = 0;
    seg_off_ = 0;
    cur_pos_ = 0;
    while (seg_idx_ < segments_.size()) {
        const std::size_t len = segments_[seg_idx_].bytes;
        if (byte_offset < cur_pos_ + len) {
            seg_off_ = byte_offset - cur_pos_;
            cur_pos_ = byte_offset;
            return;
        }
        cur_pos_ += len;
        ++seg_idx_;
    }
    cur_pos_ = byte_offset;
}

template <bool k_pack, class StagePtr>
std::size_t SegmentCursor::advance_ops(StagePtr stage_dev, std::size_t limit_bytes,
                                       std::vector<Copy>& out_ops) {
    out_ops.clear();
    if (limit_bytes == 0) return 0;
    if (stage_dev == nullptr) {
        if constexpr (k_pack) return 0;
        throw std::invalid_argument("cuda::SegmentCursor: null stage pointer");
    }
    using StageBytePtr = std::conditional_t<k_pack, std::byte*, const std::byte*>;
    auto* const stage = static_cast<StageBytePtr>(stage_dev);
    std::size_t copied = 0;
    while (copied < limit_bytes && seg_idx_ < segments_.size()) {
        const Segment& seg = segments_[seg_idx_];
        if (seg.bytes == 0 || seg_off_ >= seg.bytes) {
            ++seg_idx_;
            seg_off_ = 0;
            continue;
        }
        if (seg.ptr == nullptr) {
            throw std::invalid_argument("cuda::SegmentCursor: null segment pointer");
        }
        const std::size_t take = std::min(limit_bytes - copied, seg.bytes - seg_off_);
        if constexpr (k_pack) {
            out_ops.push_back(Copy{
                stage + copied,
                static_cast<const std::byte*>(seg.ptr) + seg_off_,
                take,
            });
        } else {
            out_ops.push_back(Copy{
                static_cast<std::byte*>(seg.ptr) + seg_off_,
                stage + copied,
                take,
            });
        }
        copied += take;
        seg_off_ += take;
        cur_pos_ += take;
        if (seg_off_ == seg.bytes) {
            ++seg_idx_;
            seg_off_ = 0;
        }
    }
    return copied;
}

std::size_t SegmentCursor::next_pack_ops(void* stage_dev, std::size_t max_bytes,
                                         std::vector<Copy>& out_ops) {
    return advance_ops<true>(stage_dev, max_bytes, out_ops);
}

std::size_t SegmentCursor::next_unpack_ops(const void* stage_dev, std::size_t chunk_bytes,
                                           std::vector<Copy>& out_ops) {
    return advance_ops<false>(stage_dev, chunk_bytes, out_ops);
}

#if CUDART_VERSION >= 13000
namespace {

int query_current_device() noexcept {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return device;
}

int query_can_use_host_ptr(int device) noexcept {
    int can_use = 0;
    if (cudaDeviceGetAttribute(&can_use, cudaDevAttrCanUseHostPointerForRegisteredMem, device) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return can_use != 0 ? 1 : 0;
}

dma::PtrAttrs query_cuda_ptr(const void* ptr) noexcept {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        return {dma::PtrKind::unregistered, nullptr};
    }
    switch (attr.type) {
        case cudaMemoryTypeHost: return {dma::PtrKind::host_registered, attr.devicePointer};
        case cudaMemoryTypeDevice: return {dma::PtrKind::device, attr.devicePointer};
        case cudaMemoryTypeManaged: return {dma::PtrKind::managed, attr.devicePointer};
        case cudaMemoryTypeUnregistered: return {dma::PtrKind::unregistered, nullptr};
    }
    return {dma::PtrKind::unknown, nullptr};
}

DeviceAliasCache& device_alias_cache() noexcept {
    static DeviceAliasCache cache;
    return cache;
}

}  // namespace
#endif

void DmaBatch::copy_per_op_async(std::span<const Copy> ops, Stream stream) {
    for (const Copy& op : ops) {
        if (op.bytes == 0) continue;
        CUDA_CHECK(cudaMemcpyAsync(op.dst, op.src, op.bytes, cudaMemcpyDefault, stream));
    }
}

void DmaBatch::copy_async(std::span<const Copy> ops, Stream stream) {
    if (ops.empty()) return;
    bool has_nonzero = false;
    for (const Copy& op : ops) {
        if (op.bytes == 0) continue;
        if (op.dst == nullptr || op.src == nullptr) {
            throw std::invalid_argument("cuda::DmaBatch::copy_async: null pointer");
        }
        has_nonzero = true;
    }
    if (!has_nonzero) return;

    if (stream == nullptr || batch_disabled_) {
        copy_per_op_async(ops, stream);
        return;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess) {
        (void)cudaGetLastError();
        capture_status = cudaStreamCaptureStatusNone;
    }
    if (capture_status != cudaStreamCaptureStatusNone) {
        copy_per_op_async(ops, stream);
        return;
    }

#if CUDART_VERSION >= 13000
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    std::size_t attr_idx = 0;
    const bool needs_alias =
        force_alias_ ||
        device_alias_cache().needs_device_alias(query_current_device(), query_can_use_host_ptr);

    std::size_t offset = 0;
    while (offset < ops.size()) {
        const std::size_t wave_start = offset;
        const dma::Wave wave = dma::plan_wave(ops, offset, needs_alias, query_cuda_ptr);
        offset = wave.next_offset;
        if (wave.count == 0) break;
        if (wave.saw_pageable_src) {
            perf::state().note("pageable_h2d",
                               "cuda::DmaBatch copied from unregistered pageable host memory");
        }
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

}  // namespace seppia::cuda

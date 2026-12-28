#include "cuda/dma.h"

#include "core/perf.h"
#include "cuda/check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace seppia::cuda {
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

dma::DmaPtrAttrs query_cuda_ptr(const void* ptr) noexcept {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        return {dma::DmaPtrKind::unregistered, nullptr};
    }
    switch (attr.type) {
        case cudaMemoryTypeHost: return {dma::DmaPtrKind::host_registered, attr.devicePointer};
        case cudaMemoryTypeDevice: return {dma::DmaPtrKind::device, attr.devicePointer};
        case cudaMemoryTypeManaged: return {dma::DmaPtrKind::managed, attr.devicePointer};
        case cudaMemoryTypeUnregistered: return {dma::DmaPtrKind::unregistered, nullptr};
    }
    return {dma::DmaPtrKind::unknown, nullptr};
}

dma::DmaDeviceAliasCache& device_alias_cache() noexcept {
    static dma::DmaDeviceAliasCache cache;
    return cache;
}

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
        const dma::DmaResolvedWave wave =
            dma::plan_dma_wave(ops, offset, needs_alias, query_cuda_ptr);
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

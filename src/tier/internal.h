#pragma once

#include "core/cuda_check.h"
#include "core/memory.h"
#include "seppia/tier.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace seppia::tier {

cuda::PinnedHost pin_host(std::size_t budget_bytes);
std::unique_ptr<Store> open_host(cuda::PinnedHost pinned, std::unique_ptr<Store> spill_tier);

template <class SpanT>
std::size_t validate_spans(std::span<const SpanT> spans, const char* owner, const char* op) {
    std::size_t total_bytes = 0;
    for (const SpanT& s : spans) {
        if (s.effective_stride_bytes() < s.row_bytes) {
            throw std::invalid_argument(std::string("tier::") + owner + "::" + op +
                                        ": stride_bytes < row_bytes");
        }
        if (s.rows > 0 && s.row_bytes > std::numeric_limits<std::size_t>::max() / s.rows) {
            throw std::invalid_argument(std::string("tier::") + owner + "::" + op +
                                        ": span byte count overflow");
        }
        const std::size_t packed = s.packed_bytes();
        if (packed > 0 && s.ptr == nullptr) {
            throw std::invalid_argument(std::string("tier::") + owner + "::" + op +
                                        ": non-empty span has null pointer");
        }
        if (packed > std::numeric_limits<std::size_t>::max() - total_bytes) {
            throw std::invalid_argument(std::string("tier::") + owner + "::" + op +
                                        ": total span bytes overflow");
        }
        total_bytes += packed;
    }
    return total_bytes;
}

inline void copy_spans_d2h(std::byte* dst, std::span<const ConstDeviceSpan> src, Stream stream) {
    for (const ConstDeviceSpan& s : src) {
        const std::size_t packed = s.packed_bytes();
        if (packed == 0) continue;
        if (s.rows == 1 || s.effective_stride_bytes() == s.row_bytes) {
            CUDA_CHECK(cudaMemcpyAsync(dst, s.ptr, packed, cudaMemcpyDefault, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(dst, s.row_bytes, s.ptr, s.effective_stride_bytes(),
                                         s.row_bytes, s.rows, cudaMemcpyDefault, stream));
        }
        dst += packed;
    }
}

inline void copy_spans_h2d(const std::byte* src, std::span<const DeviceSpan> dst, Stream stream) {
    for (const DeviceSpan& s : dst) {
        const std::size_t packed = s.packed_bytes();
        if (packed == 0) continue;
        if (s.rows == 1 || s.effective_stride_bytes() == s.row_bytes) {
            CUDA_CHECK(cudaMemcpyAsync(s.ptr, src, packed, cudaMemcpyDefault, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(s.ptr, s.effective_stride_bytes(), src, s.row_bytes,
                                         s.row_bytes, s.rows, cudaMemcpyDefault, stream));
        }
        src += packed;
    }
}

}  // namespace seppia::tier

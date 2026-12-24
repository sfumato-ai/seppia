#pragma once

#include "core/cuda_check.h"
#include "core/memory.h"
#include "seppia/tier.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace seppia::tier {

std::unique_ptr<Store> open_host(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier);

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

inline void copy_spans_d2h_slice(std::byte* dst, std::size_t offset_bytes,
                                 std::size_t chunk_bytes, std::span<const ConstDeviceSpan> src,
                                 Stream stream) {
    if (chunk_bytes == 0) return;
    const std::size_t chunk_end = offset_bytes + chunk_bytes;
    std::size_t span_start = 0;
    for (const ConstDeviceSpan& s : src) {
        const std::size_t packed = s.packed_bytes();
        if (packed == 0) continue;
        const std::size_t span_end = span_start + packed;
        if (span_end <= offset_bytes) {
            span_start = span_end;
            continue;
        }
        if (span_start >= chunk_end) break;

        const std::size_t lo = std::max(span_start, offset_bytes);
        const std::size_t hi = std::min(span_end, chunk_end);
        const std::size_t local_off = lo - span_start;
        const std::size_t copy_bytes = hi - lo;
        std::byte* dst_ptr = dst + (lo - offset_bytes);
        const auto* src_base = static_cast<const std::byte*>(s.ptr);
        const std::size_t stride = s.effective_stride_bytes();

        if (s.rows == 1 || stride == s.row_bytes) {
            CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src_base + local_off, copy_bytes,
                                       cudaMemcpyDefault, stream));
        } else {
            std::size_t rem = copy_bytes;
            std::size_t cur_off = local_off;
            while (rem > 0) {
                const std::size_t row = cur_off / s.row_bytes;
                const std::size_t col = cur_off % s.row_bytes;
                if (col == 0 && rem >= s.row_bytes) {
                    const std::size_t full_rows = rem / s.row_bytes;
                    CUDA_CHECK(cudaMemcpy2DAsync(dst_ptr, s.row_bytes, src_base + row * stride,
                                                 stride, s.row_bytes, full_rows,
                                                 cudaMemcpyDefault, stream));
                    const std::size_t step = full_rows * s.row_bytes;
                    dst_ptr += step;
                    cur_off += step;
                    rem -= step;
                } else {
                    const std::size_t take = std::min(rem, s.row_bytes - col);
                    CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src_base + row * stride + col, take,
                                               cudaMemcpyDefault, stream));
                    dst_ptr += take;
                    cur_off += take;
                    rem -= take;
                }
            }
        }
        span_start = span_end;
    }
}

inline void copy_spans_h2d_slice(const std::byte* src, std::size_t offset_bytes,
                                 std::size_t chunk_bytes, std::span<const DeviceSpan> dst,
                                 Stream stream) {
    if (chunk_bytes == 0) return;
    const std::size_t chunk_end = offset_bytes + chunk_bytes;
    std::size_t span_start = 0;
    for (const DeviceSpan& s : dst) {
        const std::size_t packed = s.packed_bytes();
        if (packed == 0) continue;
        const std::size_t span_end = span_start + packed;
        if (span_end <= offset_bytes) {
            span_start = span_end;
            continue;
        }
        if (span_start >= chunk_end) break;

        const std::size_t lo = std::max(span_start, offset_bytes);
        const std::size_t hi = std::min(span_end, chunk_end);
        const std::size_t local_off = lo - span_start;
        const std::size_t copy_bytes = hi - lo;
        const std::byte* src_ptr = src + (lo - offset_bytes);
        auto* dst_base = static_cast<std::byte*>(s.ptr);
        const std::size_t stride = s.effective_stride_bytes();

        if (s.rows == 1 || stride == s.row_bytes) {
            CUDA_CHECK(cudaMemcpyAsync(dst_base + local_off, src_ptr, copy_bytes,
                                       cudaMemcpyDefault, stream));
        } else {
            std::size_t rem = copy_bytes;
            std::size_t cur_off = local_off;
            while (rem > 0) {
                const std::size_t row = cur_off / s.row_bytes;
                const std::size_t col = cur_off % s.row_bytes;
                if (col == 0 && rem >= s.row_bytes) {
                    const std::size_t full_rows = rem / s.row_bytes;
                    CUDA_CHECK(cudaMemcpy2DAsync(dst_base + row * stride, stride, src_ptr,
                                                 s.row_bytes, s.row_bytes, full_rows,
                                                 cudaMemcpyDefault, stream));
                    const std::size_t step = full_rows * s.row_bytes;
                    src_ptr += step;
                    cur_off += step;
                    rem -= step;
                } else {
                    const std::size_t take = std::min(rem, s.row_bytes - col);
                    CUDA_CHECK(cudaMemcpyAsync(dst_base + row * stride + col, src_ptr, take,
                                               cudaMemcpyDefault, stream));
                    src_ptr += take;
                    cur_off += take;
                    rem -= take;
                }
            }
        }
        span_start = span_end;
    }
}

}  // namespace seppia::tier

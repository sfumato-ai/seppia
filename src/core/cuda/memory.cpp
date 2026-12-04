#include "core/cuda/memory.h"

#include "core/cuda/check.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "core/host/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::cuda {
namespace {

constexpr std::size_t k_hugepage_bytes = std::size_t{2} << 20;

bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept {
    if (bytes == 0) return false;
    const std::size_t avail = os::ram_available_bytes();
    if (avail == 0) return true;
    return bytes <= avail && (avail - bytes) >= headroom_bytes;
}

void copy_checked_async(void* dst, const void* src, std::size_t count_bytes, cudaMemcpyKind kind,
                        Stream stream, const char* op) {
    if (count_bytes == 0) return;
    if (dst == nullptr || src == nullptr) {
        throw std::invalid_argument(std::string("cuda::DeviceBuffer::") + op + ": null pointer");
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, src, count_bytes, kind, stream));
}

}  // namespace

DeviceBuffer::DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes == 0) return;
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        CUDA_CHECK(err);
    }
    data_ = ptr;
}

DeviceBuffer::~DeviceBuffer() noexcept { reset(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

void DeviceBuffer::require_range(std::size_t offset_bytes, std::size_t count_bytes,
                                 const char* op) const {
    if (offset_bytes > bytes_ || count_bytes > bytes_ - offset_bytes) {
        throw std::out_of_range(std::string("cuda::DeviceBuffer::") + op + ": range out of bounds");
    }
}

void DeviceBuffer::zero_async(Stream stream) {
    if (bytes_ == 0) return;
    CUDA_CHECK(cudaMemsetAsync(data_, 0, bytes_, stream));
}

void DeviceBuffer::copy_from_host_async(const void* src, std::size_t count_bytes, Stream stream,
                                        std::size_t offset_bytes) {
    require_range(offset_bytes, count_bytes, "copy_from_host_async");
    copy_checked_async(static_cast<std::byte*>(data_) + offset_bytes, src, count_bytes,
                       cudaMemcpyHostToDevice, stream, "copy_from_host_async");
}

void DeviceBuffer::copy_to_host_async(void* dst, std::size_t count_bytes, Stream stream,
                                      std::size_t offset_bytes) const {
    require_range(offset_bytes, count_bytes, "copy_to_host_async");
    copy_checked_async(dst, static_cast<const std::byte*>(data_) + offset_bytes, count_bytes,
                       cudaMemcpyDeviceToHost, stream, "copy_to_host_async");
}

void DeviceBuffer::copy_from_device_async(const void* src, std::size_t count_bytes, Stream stream,
                                          std::size_t offset_bytes) {
    require_range(offset_bytes, count_bytes, "copy_from_device_async");
    copy_checked_async(static_cast<std::byte*>(data_) + offset_bytes, src, count_bytes,
                       cudaMemcpyDeviceToDevice, stream, "copy_from_device_async");
}

void* DeviceBuffer::release() noexcept {
    bytes_ = 0;
    return std::exchange(data_, nullptr);
}

void DeviceBuffer::reset() noexcept {
    if (data_ != nullptr) {
        (void)cudaFree(data_);
        data_ = nullptr;
    }
    bytes_ = 0;
}

PinnedHost::PinnedHost(std::size_t bytes, UnpinnedTag) {
    if (bytes == 0) throw std::invalid_argument("cuda::PinnedHost: bytes must be nonzero");
    if (bytes >= k_hugepage_bytes) {
        const std::size_t aligned = math::align_up(bytes, k_hugepage_bytes);
        void* huge = nullptr;
        try {
            huge = os::alloc_hugepage(aligned);
        } catch (...) {
            huge = nullptr;
        }
        if (huge != nullptr) {
            data_ = static_cast<std::byte*>(huge);
            bytes_ = bytes;
            mapped_bytes_ = aligned;
            backing_ = Backing::hugepage;
            return;
        }
    }
    const std::size_t pg = os::page_size_bytes();
    const std::size_t aligned = math::align_up(bytes, pg);
    data_ = static_cast<std::byte*>(os::alloc_aligned(aligned, pg));
    bytes_ = bytes;
    mapped_bytes_ = aligned;
    backing_ = Backing::aligned;
}

PinnedHost PinnedHost::unpinned(std::size_t bytes) { return PinnedHost(bytes, UnpinnedTag{}); }

PinnedHost::PinnedHost(std::size_t bytes, std::size_t headroom_bytes)
    : PinnedHost(bytes, UnpinnedTag{}) {
    (void)pin(0, bytes_, headroom_bytes, "host_pin_pageable");
}

bool PinnedHost::pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes,
                     const char* perf_key) {
    unpin();
    if (!data_ || bytes == 0 || offset_bytes >= bytes_) return true;
    const std::size_t clamped = std::min(bytes, bytes_ - offset_bytes);
    const std::size_t pg = os::page_size_bytes();
    const std::size_t start = (offset_bytes / pg) * pg;
    const std::size_t end = std::min(mapped_bytes_, math::align_up(offset_bytes + clamped, pg));
    const std::size_t span = end - start;
    if (span == 0) return true;

    const std::size_t avail = os::ram_available_bytes();
    if (avail > 0 && (span > avail || headroom_bytes > avail - span)) {
        if (perf_key) perf::state().note(perf_key, "low_host_ram");
        return false;
    }
    if (!os::within_pin_limit(span)) {
        if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
        return false;
    }
    const cudaError_t err = cudaHostRegister(data_ + start, span, cudaHostRegisterPortable);
    if (err == cudaSuccess) {
        pinned_base_ = data_ + start;
        pinned_bytes_ = span;
        is_pinned_ = true;
        return true;
    }
    (void)cudaGetLastError();
    if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
    return false;
}

void PinnedHost::unpin() noexcept {
    if (is_pinned_ && pinned_base_ != nullptr) {
        (void)cudaHostUnregister(pinned_base_);
    }
    pinned_base_ = nullptr;
    pinned_bytes_ = 0;
    is_pinned_ = false;
}

PinnedHost::~PinnedHost() noexcept { reset(); }

PinnedHost::PinnedHost(PinnedHost&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      pinned_base_(std::exchange(other.pinned_base_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      pinned_bytes_(std::exchange(other.pinned_bytes_, 0)),
      backing_(std::exchange(other.backing_, Backing::none)),
      is_pinned_(std::exchange(other.is_pinned_, false)) {}

PinnedHost& PinnedHost::operator=(PinnedHost&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        pinned_base_ = std::exchange(other.pinned_base_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        pinned_bytes_ = std::exchange(other.pinned_bytes_, 0);
        backing_ = std::exchange(other.backing_, Backing::none);
        is_pinned_ = std::exchange(other.is_pinned_, false);
    }
    return *this;
}

void PinnedHost::reset() noexcept {
    unpin();
    if (data_ != nullptr) {
        switch (backing_) {
            case Backing::none:
                break;
            case Backing::hugepage:
                os::free_hugepage(data_, mapped_bytes_);
                break;
            case Backing::aligned:
                os::free_aligned(data_);
                break;
        }
        data_ = nullptr;
    }
    bytes_ = 0;
    mapped_bytes_ = 0;
    backing_ = Backing::none;
}

MappedHost::MappedHost(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("cuda::MappedHost: bytes must be nonzero");
    void* ptr = nullptr;
    const cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        CUDA_CHECK(err);
    }
    void* dev = nullptr;
    const cudaError_t dev_err = cudaHostGetDevicePointer(&dev, ptr, 0);
    if (dev_err != cudaSuccess) {
        (void)cudaFreeHost(ptr);
        CUDA_CHECK(dev_err);
    }
    std::memset(ptr, 0, bytes);
    data_ = ptr;
    device_ptr_ = dev;
    bytes_ = bytes;
}

MappedHost::~MappedHost() noexcept { reset(); }

MappedHost::MappedHost(MappedHost&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      device_ptr_(std::exchange(other.device_ptr_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)) {}

MappedHost& MappedHost::operator=(MappedHost&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        device_ptr_ = std::exchange(other.device_ptr_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

void MappedHost::reset() noexcept {
    if (data_ != nullptr) {
        (void)cudaFreeHost(data_);
        data_ = nullptr;
    }
    device_ptr_ = nullptr;
    bytes_ = 0;
}

std::optional<PinnedHost> try_pin(std::size_t bytes, std::size_t headroom_bytes) {
    if (bytes == 0) return std::nullopt;
    try {
        return PinnedHost(bytes, headroom_bytes);
    } catch (...) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
}

std::optional<MappedHost> try_map(std::size_t bytes, std::size_t headroom_bytes) {
    if (!has_ram_headroom(bytes, headroom_bytes) || !os::within_pin_limit(bytes)) return std::nullopt;
    try {
        return MappedHost(bytes);
    } catch (...) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
}

}  // namespace seppia::cuda

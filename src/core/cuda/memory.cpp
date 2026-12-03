#include "core/cuda/memory.h"

#include "core/cuda/check.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "core/host/perf.h"

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::cuda {
namespace {

constexpr std::size_t k_hugepage_bytes = std::size_t{2} << 20;
constexpr std::size_t k_pageable_align_bytes = 64;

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

PinnedHost::PinnedHost(std::size_t bytes, bool allow_pageable) {
    if (bytes == 0) throw std::invalid_argument("cuda::PinnedHost: bytes must be nonzero");
    const bool try_lock = !allow_pageable || os::within_pin_limit(bytes);

    if (bytes >= k_hugepage_bytes) {
        const std::size_t aligned = math::align_up(bytes, k_hugepage_bytes);
        void* huge = nullptr;
        try {
            huge = os::alloc_hugepage(aligned);
        } catch (...) {
            huge = nullptr;
        }
        if (huge != nullptr) {
            if (!try_lock) {
                data_ = static_cast<std::byte*>(huge);
                bytes_ = bytes;
                mapped_bytes_ = aligned;
                backing_ = Backing::hugepage_pageable;
                is_pinned_ = false;
                perf::state().note("pinned_host_pageable",
                                   "exceeded SEPPIA_HOST_PIN_LIMIT_MB; using pageable host memory");
                return;
            }
            const cudaError_t err = cudaHostRegister(huge, aligned, cudaHostRegisterPortable);
            if (err == cudaSuccess) {
                data_ = static_cast<std::byte*>(huge);
                bytes_ = bytes;
                mapped_bytes_ = aligned;
                backing_ = Backing::hugepage_registered;
                is_pinned_ = true;
                return;
            }
            (void)cudaGetLastError();
            if (allow_pageable && err == cudaErrorMemoryAllocation) {
                data_ = static_cast<std::byte*>(huge);
                bytes_ = bytes;
                mapped_bytes_ = aligned;
                backing_ = Backing::hugepage_pageable;
                is_pinned_ = false;
                perf::state().note("pinned_host_pageable",
                                   "cudaHostRegister hit OS pin quota; using pageable host memory");
                return;
            }
            os::free_hugepage(huge, aligned);
            perf::state().note("pinned_no_hugepage", "hugepage registration failed; using cudaHostAlloc");
        }
    }

    if (try_lock) {
        void* ptr = nullptr;
        const cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable);
        if (err == cudaSuccess) {
            data_ = static_cast<std::byte*>(ptr);
            bytes_ = bytes;
            mapped_bytes_ = bytes;
            backing_ = Backing::cuda_pinned;
            is_pinned_ = true;
            return;
        }
        (void)cudaGetLastError();
        if (!allow_pageable) CUDA_CHECK(err);
    }

    data_ = static_cast<std::byte*>(os::alloc_aligned(bytes, k_pageable_align_bytes));
    bytes_ = bytes;
    mapped_bytes_ = bytes;
    backing_ = Backing::aligned_pageable;
    is_pinned_ = false;
    perf::state().note("pinned_host_pageable",
                       try_lock ? "cudaHostAlloc failed; using aligned pageable host memory"
                                : "exceeded SEPPIA_HOST_PIN_LIMIT_MB; using aligned pageable host memory");
}

PinnedHost::~PinnedHost() noexcept { reset(); }

PinnedHost::PinnedHost(PinnedHost&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      backing_(std::exchange(other.backing_, Backing::none)),
      is_pinned_(std::exchange(other.is_pinned_, false)) {}

PinnedHost& PinnedHost::operator=(PinnedHost&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        backing_ = std::exchange(other.backing_, Backing::none);
        is_pinned_ = std::exchange(other.is_pinned_, false);
    }
    return *this;
}

void PinnedHost::reset() noexcept {
    if (data_ != nullptr) {
        switch (backing_) {
            case Backing::none:
                break;
            case Backing::cuda_pinned:
                (void)cudaFreeHost(data_);
                break;
            case Backing::hugepage_registered:
                (void)cudaHostUnregister(data_);
                os::free_hugepage(data_, mapped_bytes_);
                break;
            case Backing::hugepage_pageable:
                os::free_hugepage(data_, mapped_bytes_);
                break;
            case Backing::aligned_pageable:
                os::free_aligned(data_);
                break;
        }
        data_ = nullptr;
    }
    bytes_ = 0;
    mapped_bytes_ = 0;
    backing_ = Backing::none;
    is_pinned_ = false;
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

std::optional<PinnedHost> try_pin(std::size_t bytes, std::size_t headroom_bytes, bool allow_pageable) {
    if (!has_ram_headroom(bytes, headroom_bytes)) return std::nullopt;
    try {
        return PinnedHost(bytes, allow_pageable);
    } catch (...) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
}

std::optional<MappedHost> try_map(std::size_t bytes, std::size_t headroom_bytes) {
    if (!has_ram_headroom(bytes, headroom_bytes)) return std::nullopt;
    try {
        return MappedHost(bytes);
    } catch (...) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
}

}  // namespace seppia::cuda

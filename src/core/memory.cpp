#include "core/memory.h"

#include "core/capacity.h"
#include "core/capacity_host.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/os.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::cuda {
namespace {

using admission::Amount;
using admission::Exhausted;
using admission::Ledger;
using admission::Resource;
using admission::ResourceKind;
using detail::format_mib;

constexpr Resource k_ram{ResourceKind::ram};
constexpr Resource k_commit{ResourceKind::commit};
constexpr Resource k_cgroup{ResourceKind::cgroup};
constexpr Resource k_pin{ResourceKind::pin};

struct PinUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::size_t align_page_checked(std::size_t bytes) {
    if (!bytes) throw std::invalid_argument("host buffer size must be nonzero");
    return checked::align_up(bytes, os::page_size_bytes());
}

void check_host_headroom_overflow(const Ledger& ledger, std::span<const Amount> demand) {
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    for (const auto& req : demand) {
        if (req.floor_bytes == 0) continue;
        if (req.bytes > k_max - req.floor_bytes) {
            throw Exhausted(req.resource, "host headroom", k_max, req.bytes);
        }
        const auto inspected = ledger.inspect(req.resource);
        if (!inspected || !inspected->is_resolved) continue;
        const auto& acc = inspected->account;
        const std::size_t eff_floor = std::max(acc.floor_bytes, req.floor_bytes);
        const bool overflows_required =
            eff_floor > k_max - acc.charged_bytes || req.bytes > k_max - acc.pending_bytes ||
            (eff_floor + acc.charged_bytes) > k_max - (acc.pending_bytes + req.bytes);
        if (overflows_required) {
            throw Exhausted(req.resource, "host headroom", k_max, req.bytes);
        }
    }
}

Ledger::Grant reserve_host(std::size_t bytes, std::optional<std::size_t> pin_bytes = {},
                           std::size_t floor_bytes = 0) {
    auto& ledger = memory_ledger();
    std::array<Amount, 4> requests{{{k_ram, bytes, floor_bytes}, {k_commit, bytes, floor_bytes}}};
    std::size_t count = 2;
    if (ledger.inspect(k_cgroup)) requests[count++] = {k_cgroup, bytes, floor_bytes};
    if (pin_bytes) requests[count++] = {k_pin, *pin_bytes, 0};
    const auto demand = std::span(requests).first(count);
    auto reserve_checked = [&] {
        check_host_headroom_overflow(ledger, demand);
        try {
            return ledger.reserve(demand);
        } catch (const std::overflow_error&) {
            if (floor_bytes == 0) throw;
            throw Exhausted(k_ram, "host headroom", std::numeric_limits<std::size_t>::max(), bytes);
        }
    };
    try {
        return reserve_checked();
    } catch (const Exhausted& error) {
        if (!os::k_is_windows || (error.resource != k_ram && error.resource != k_commit)) throw;
        if (bytes > std::numeric_limits<std::size_t>::max() - floor_bytes) throw;
        const auto pin = ledger.inspect(k_pin)->account;
        if (pin_bytes && *pin_bytes && pin.cap_bytes &&
            !detail::fits_pin_quota(*pin_bytes, pin.owned_bytes + pin.pending_owned_bytes,
                                    *pin.cap_bytes, os::page_size_bytes())) throw;
        os::trim_working_set();
        refresh_host_memory();
        return reserve_checked();
    }
}

void fault_host_pages(std::byte* data, std::size_t mapped_bytes) noexcept {
    const auto page = os::page_size_bytes();
    for (std::size_t offset = 0; offset < mapped_bytes; offset += page) {
        data[offset] = std::byte{};
    }
}

void report_pressure(const Exhausted& error, std::size_t span_bytes, std::size_t headroom_bytes,
                     const char* perf_key, std::string* error_out) {
    const bool is_quota = error.resource == k_pin && error.shortfall_bytes.has_value();
    if (perf_key) {
        const char* reason = is_quota ? "pin_quota" : "low_host_ram";
        perf::state().note(perf_key, error.shortfall_bytes ? reason : "cudaHostRegister_fallback");
    }
    if (!error_out) return;
    if (!error.shortfall_bytes) {
        *error_out = std::string(error.what()) + " failed: out of memory";
        return;
    }
    const auto account = memory_ledger().inspect(error.resource)->account;
    const auto request = "requested " + format_mib(span_bytes) + " MiB";
    if (is_quota) {
        *error_out = request + " + currently pinned " + format_mib(account.owned_bytes) +
                     " MiB exceeds host pin limit " + format_mib(account.cap_bytes.value()) +
                     " MiB (override via SEPPIA_HOST_PIN_LIMIT_MB)";
    } else {
        *error_out = request + " exceeds available host RAM " + format_mib(account.free_bytes) +
                     " MiB (headroom " +
                     format_mib(std::max(headroom_bytes, os::host_pin_headroom_bytes())) + " MiB)";
    }
}

int pin_device(const char* operation) {
    if (!has_driver()) {
        throw PinUnavailable(std::string(operation) + " failed: NVIDIA CUDA driver not found");
    }
    int device = -1;
    const auto status = cudaGetDevice(&device);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        (void)cudaGetLastError();
        throw PinUnavailable(std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
    CUDA_CHECK(status);
    return device;
}

void check_pin_status(cudaError_t status, const char* operation, int device) {
    const bool healthy = (status == cudaErrorOperatingSystem)
                             ? is_device_healthy_after_os_error(device)
                             : false;
    switch (classify_pin_status(static_cast<int>(status), healthy)) {
        case PinStatus::ok:
            return;
        case PinStatus::exhausted:
            clear_nonfatal_error();
            throw Exhausted(k_pin, operation);
        case PinStatus::unavailable:
            clear_nonfatal_error();
            throw PinUnavailable(std::string(operation) + " failed: " + cudaGetErrorString(status));
        case PinStatus::error:
            if (status == cudaErrorOperatingSystem) {
                throw Error(status, true,
                            std::string(operation) + ": " + cudaGetErrorName(status) + ": " +
                                cudaGetErrorString(status));
            }
            check(status, operation, __FILE__, __LINE__);
    }
}

}  // namespace

bool has_driver() noexcept {
    static const bool present = os::open_cuda_driver_library() != nullptr;
    return present;
}

DeviceBuffer::DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes == 0) return;
    if (!has_driver()) throw std::runtime_error("cuda::DeviceBuffer: NVIDIA CUDA driver not found");
    CUDA_CHECK(cudaGetDevice(&device_));
    const admission::Resource device{admission::ResourceKind::device, device_};
    grant_ = memory_ledger().reserve(std::array{admission::Amount{device, bytes}});
    void* ptr = nullptr;
    grant_.back([&] {
        const auto status = cudaMalloc(&ptr, bytes);
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw admission::Exhausted(device, "cudaMalloc");
        }
        CUDA_CHECK(status);
    }, [&] {
        if (ptr) CUDA_CHECK(cudaFree(ptr));
    });
    data_ = ptr;
}

DeviceBuffer::~DeviceBuffer() noexcept { reset(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      device_(other.device_), grant_(std::move(other.grant_)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        device_ = other.device_;
        grant_ = std::move(other.grant_);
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
    if (count_bytes == 0) return;
    if (data_ == nullptr || src == nullptr) {
        throw std::invalid_argument("cuda::DeviceBuffer::copy_from_host_async: null pointer");
    }
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(data_) + offset_bytes, src, count_bytes,
                               cudaMemcpyHostToDevice, stream));
}

void DeviceBuffer::reset() noexcept {
    if (data_ != nullptr) {
        grant_.teardown([this] {
            NothrowDeviceGuard guard(device_);
            CUDA_CHECK(cudaFree(data_));
        });
        data_ = nullptr;
    }
    bytes_ = 0;
}

PinnedHost::PinnedHost(std::size_t bytes, std::size_t mapped_bytes, Ledger::Grant backing)
    : bytes_(bytes), mapped_bytes_(mapped_bytes), backing_(std::move(backing)) {
    backing_.back([this] {
        try {
            data_ = static_cast<std::byte*>(os::alloc_host_huge(mapped_bytes_));
        } catch (const std::bad_alloc&) {
            throw Exhausted(k_ram, "host allocation");
        }
    });
}

PinnedHost PinnedHost::unpinned(std::size_t bytes) {
    const auto mapped = align_page_checked(bytes);
    refresh_host_memory();
    PinnedHost buffer(bytes, mapped, reserve_host(mapped));
    fault_host_pages(buffer.data_, buffer.mapped_bytes_);
    return buffer;
}

std::size_t PinnedHost::total_pinned_bytes() noexcept {
    const auto account = memory_ledger().inspect(k_pin)->account;
    return account.owned_bytes + account.pending_owned_bytes;
}

PinnedHost::PinnedHost(std::size_t bytes, std::size_t headroom_bytes)
    : PinnedHost(bytes, align_page_checked(bytes),
                 reserve_host(align_page_checked(bytes), std::nullopt,
                              std::max(headroom_bytes, refresh_host_memory()))) {
    if (!pin(0, bytes_, headroom_bytes)) {
        fault_host_pages(data_, mapped_bytes_);
    }
}

void PinnedHost::register_pages(std::byte* base, std::size_t span_bytes, Ledger::Grant pin) {
    pin.back([&] {
        device_ = pin_device("cudaHostRegister");
        check_pin_status(cudaHostRegister(base, span_bytes, cudaHostRegisterPortable |
                                         cudaHostRegisterMapped), "cudaHostRegister", device_);
        pinned_base_ = base;
        if (base == data_) {
            const auto status = cudaHostGetDevicePointer(&device_ptr_, base, 0);
            if (status == cudaErrorNotSupported) {
                (void)cudaGetLastError();
                device_ptr_ = nullptr;
            } else {
                CUDA_CHECK(status);
            }
        }
    }, [this] {
        if (pinned_base_) unregister_pages();
    });
    pinned_bytes_ = span_bytes;
    pin_ = std::move(pin);
}

bool PinnedHost::pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes,
                     const char* perf_key, std::string* error_out) {
    if (error_out) error_out->clear();
    if (!bytes) {
        unpin();
        return true;
    }
    if (!data_ || offset_bytes >= bytes_ || bytes > bytes_ - offset_bytes) {
        throw std::out_of_range("cuda::PinnedHost::pin: range out of bounds");
    }
    const auto page = os::page_size_bytes();
    const auto first = offset_bytes - offset_bytes % page;
    const auto span = align_page_checked(offset_bytes + bytes) - first;
    try {
        const auto floor = std::max(headroom_bytes, refresh_host_memory());
        std::byte* prev_base = pinned_base_;
        std::size_t prev_bytes = pinned_bytes_;
        if (prev_base) {
            if (prev_base == data_ + first && prev_bytes == span) return true;
            const auto delta = span > prev_bytes ? span - prev_bytes : 0;
            Ledger::Grant delta_grant;
            if (delta > 0) delta_grant = reserve_host(0, delta, floor);
            unpin();
            delta_grant = {};
        }
        try {
            register_pages(data_ + first, span, reserve_host(0, span, floor));
            return true;
        } catch (...) {
            if (prev_base) {
                try {
                    register_pages(prev_base, prev_bytes, reserve_host(0, prev_bytes));
                } catch (...) {
                    if (perf_key) perf::state().note(perf_key, "cudaHostRegister_rollback_failed");
                }
            }
            throw;
        }
    } catch (const Exhausted& error) {
        report_pressure(error, span, headroom_bytes, perf_key, error_out);
    } catch (const PinUnavailable& error) {
        if (error_out) *error_out = error.what();
        if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
    }
    return false;
}

void PinnedHost::unregister_pages() {
    try {
        NothrowDeviceGuard guard(device_);
        CUDA_CHECK(cudaHostUnregister(pinned_base_));
    } catch (...) {
        pinned_base_ = nullptr;
        device_ptr_ = nullptr;
        pinned_bytes_ = 0;
        device_ = -1;
        throw;
    }
    pinned_base_ = nullptr;
    device_ptr_ = nullptr;
    pinned_bytes_ = 0;
    device_ = -1;
}

void PinnedHost::unpin() {
    if (pinned_base_) pin_.release([this] { unregister_pages(); });
}

void* PinnedHost::device_ptr() const noexcept { return device_ptr_; }

void* PinnedHost::device_ptr(std::string* error_out) const {
    if (error_out) {
        error_out->clear();
        if (!device_ptr_) {
            *error_out = pinned_base_ && pinned_base_ == data_
                ? "cudaHostGetDevicePointer failed: mapping unsupported"
                : "cudaHostGetDevicePointer failed: buffer is not pinned";
        }
    }
    return device_ptr_;
}

PinnedHost::~PinnedHost() noexcept { reset(); }

PinnedHost::PinnedHost(PinnedHost&& other) noexcept { *this = std::move(other); }

PinnedHost& PinnedHost::operator=(PinnedHost&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        pinned_base_ = std::exchange(other.pinned_base_, nullptr);
        device_ptr_ = std::exchange(other.device_ptr_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        pinned_bytes_ = std::exchange(other.pinned_bytes_, 0);
        device_ = std::exchange(other.device_, -1);
        backing_ = std::move(other.backing_);
        pin_ = std::move(other.pin_);
    }
    return *this;
}

void PinnedHost::reset() noexcept {
    bool unregister_ok = true;
    if (pinned_base_) {
        pin_.teardown([this, &unregister_ok] {
            try {
                unregister_pages();
            } catch (...) {
                unregister_ok = false;
                throw;
            }
        });
    }
    if (unregister_ok) {
        if (data_ && !pinned_base_) {
            backing_.teardown([this] {
                if (!os::free_host(data_, mapped_bytes_)) {
                    throw std::runtime_error("host release failed");
                }
            });
        }
    } else {
        backing_ = {};
    }
    clear_views();
}

void PinnedHost::clear_views() noexcept {
    data_ = nullptr;
    pinned_base_ = nullptr;
    device_ptr_ = nullptr;
    bytes_ = 0;
    mapped_bytes_ = 0;
    pinned_bytes_ = 0;
    device_ = -1;
}

MappedHost::MappedHost(std::size_t bytes, std::size_t headroom_bytes) {
    const auto span = align_page_checked(bytes);
    const auto floor = std::max(headroom_bytes, refresh_host_memory());
    grant_ = reserve_host(span, span, floor);
    void* ptr = nullptr;
    void* dev = nullptr;
    grant_.back([&] {
        device_ = pin_device("cudaHostAlloc");
        check_pin_status(cudaHostAlloc(&ptr, span, cudaHostAllocPortable | cudaHostAllocMapped),
                         "cudaHostAlloc", device_);
        CUDA_CHECK(cudaHostGetDevicePointer(&dev, ptr, 0));
        SEPPIA_CHECK(dev != nullptr, "cuda::MappedHost: null device pointer");
        std::memset(ptr, 0, bytes);
    }, [&] {
        if (ptr) CUDA_CHECK(cudaFreeHost(ptr));
    });
    data_ = ptr;
    device_ptr_ = dev;
    bytes_ = bytes;
}

MappedHost::~MappedHost() noexcept { reset(); }

MappedHost::MappedHost(MappedHost&& other) noexcept { *this = std::move(other); }

MappedHost& MappedHost::operator=(MappedHost&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        device_ptr_ = std::exchange(other.device_ptr_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        device_ = std::exchange(other.device_, -1);
        grant_ = std::move(other.grant_);
    }
    return *this;
}

void MappedHost::reset() noexcept {
    if (data_) grant_.teardown([this] {
        NothrowDeviceGuard guard(device_);
        CUDA_CHECK(cudaFreeHost(data_));
    });
    data_ = nullptr;
    device_ptr_ = nullptr;
    bytes_ = 0;
    device_ = -1;
}

std::optional<PinnedHost> try_pin(std::size_t bytes, std::size_t headroom_bytes,
                                  std::string* error_out, const char* perf_key) {
    if (error_out) error_out->clear();
    const auto span = vram::align_pin_bytes(bytes, os::page_size_bytes());
    if (!span) {
        if (error_out) *error_out = bytes ? "requested size overflows page alignment" : "requested 0 bytes";
        return {};
    }
    try {
        const auto floor = std::max(headroom_bytes, refresh_host_memory());
        auto backing = reserve_host(*span, std::nullopt, floor);
        auto pin = reserve_host(0, *span, floor);
        PinnedHost buffer(bytes, *span, std::move(backing));
        buffer.register_pages(buffer.data_, *span, std::move(pin));
        return buffer;
    } catch (const Exhausted& error) {
        report_pressure(error, *span, headroom_bytes, error.shortfall_bytes ? nullptr : perf_key,
                        error_out);
    } catch (const PinUnavailable& error) {
        if (error_out) *error_out = error.what();
        if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
    }
    return {};
}

std::optional<SlicedPinnedHost> try_pin_sliced(std::size_t total_bytes, std::size_t slice_bytes,
                                               std::size_t headroom_bytes, std::string* error_out,
                                               const char* perf_key) {
    if (error_out) error_out->clear();
    if (total_bytes == 0 || slice_bytes == 0) {
        if (error_out) *error_out = "requested sliced pin size must be nonzero";
        return std::nullopt;
    }
    const std::size_t slice_count =
        (total_bytes / slice_bytes) + ((total_bytes % slice_bytes) != 0 ? std::size_t{1} : 0);
    if (slice_count == 0 || slice_count > SlicedPinnedHost::k_max_slices) {
        if (error_out) {
            *error_out = "requested sliced pin exceeds max slice count (" +
                         std::to_string(SlicedPinnedHost::k_max_slices) + ")";
        }
        return std::nullopt;
    }

    SlicedPinnedHost out;
    out.slices_.reserve(slice_count);
    std::size_t offset_bytes = 0;
    for (std::size_t s = 0; s < slice_count; ++s) {
        const std::size_t chunk_bytes = std::min(slice_bytes, total_bytes - offset_bytes);
        auto slice = try_pin(chunk_bytes, headroom_bytes, error_out, perf_key);
        if (!slice || slice->device_ptr(error_out) == nullptr) {
            out.reset();
            return std::nullopt;
        }
        out.slices_.push_back(std::move(*slice));
        offset_bytes += chunk_bytes;
    }
    out.total_bytes_ = total_bytes;
    out.slice_bytes_ = slice_bytes;
    return out;
}

std::optional<MappedHost> try_map(std::size_t bytes, std::size_t headroom_bytes) {
    if (!vram::align_pin_bytes(bytes, os::page_size_bytes())) return {};
    try {
        return MappedHost(bytes, headroom_bytes);
    } catch (const Exhausted&) {
        return {};
    } catch (const PinUnavailable&) {
        return {};
    }
}

}  // namespace seppia::cuda

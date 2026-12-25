#pragma once

#include "core/admission.h"
#include "core/parse.h"
#include "seppia/types.h"
#include "seppia/vram.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace seppia::cuda {

bool has_driver() noexcept;

class DeviceBuffer {
  public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(std::size_t bytes);
    ~DeviceBuffer() noexcept;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void zero_async(Stream stream);
    void copy_from_host_async(const void* src, std::size_t count_bytes, Stream stream,
                              std::size_t offset_bytes = 0);

    void* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    void require_range(std::size_t offset_bytes, std::size_t count_bytes, const char* op) const;

    void* data_ = nullptr;
    std::size_t bytes_ = 0;
    int device_ = -1;
    admission::Ledger::Grant grant_;
};

class PinnedHost {
  public:
    PinnedHost() noexcept = default;
    explicit PinnedHost(std::size_t bytes, std::size_t headroom_bytes = 0);
    ~PinnedHost() noexcept;

    PinnedHost(const PinnedHost&) = delete;
    PinnedHost& operator=(const PinnedHost&) = delete;
    PinnedHost(PinnedHost&& other) noexcept;
    PinnedHost& operator=(PinnedHost&& other) noexcept;

    static PinnedHost unpinned(std::size_t bytes);
    static std::size_t total_pinned_bytes() noexcept;

    bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0,
             const char* perf_key = "host_pin_pageable", std::string* error_out = nullptr);
    void unpin();

    std::byte* data() const noexcept { return data_; }
    void* device_ptr() const noexcept;
    void* device_ptr(std::string* error_out) const;
    std::size_t bytes() const noexcept { return bytes_; }
    bool is_pinned() const noexcept { return pinned_base_ != nullptr; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    friend std::optional<PinnedHost> try_pin(std::size_t, std::size_t, std::string*, const char*);
    PinnedHost(std::size_t bytes, std::size_t mapped_bytes, admission::Ledger::Grant backing);
    void register_pages(std::byte* base, std::size_t span_bytes, admission::Ledger::Grant pin);
    void unregister_pages();
    void clear_views() noexcept;

    std::byte* data_ = nullptr;
    std::byte* pinned_base_ = nullptr;
    void* device_ptr_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t pinned_bytes_ = 0;
    int device_ = -1;
    admission::Ledger::Grant backing_;
    admission::Ledger::Grant pin_;
};

class MappedHost {
  public:
    MappedHost() noexcept = default;
    explicit MappedHost(std::size_t bytes, std::size_t headroom_bytes = 0);
    ~MappedHost() noexcept;

    MappedHost(const MappedHost&) = delete;
    MappedHost& operator=(const MappedHost&) = delete;
    MappedHost(MappedHost&& other) noexcept;
    MappedHost& operator=(MappedHost&& other) noexcept;

    void* data() const noexcept { return data_; }
    void* device_ptr() const noexcept { return device_ptr_; }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    void* data_ = nullptr;
    void* device_ptr_ = nullptr;
    std::size_t bytes_ = 0;
    int device_ = -1;
    admission::Ledger::Grant grant_;
};

namespace detail {

using parse::format_mib;

constexpr bool fits_pin_quota(std::size_t bytes, std::size_t pinned_bytes, std::size_t limit_bytes,
                              std::size_t page_bytes) noexcept {
    const auto span = vram::align_pin_bytes(bytes, page_bytes);
    return span.has_value() && *span <= limit_bytes && pinned_bytes <= limit_bytes - *span;
}

}  // namespace detail

class SlicedPinnedHost {
  public:
    static constexpr std::size_t k_max_slices = 16;
    static constexpr std::size_t k_default_slice_bytes = std::size_t{2} << 30;

    SlicedPinnedHost() noexcept = default;
    ~SlicedPinnedHost() noexcept = default;

    SlicedPinnedHost(const SlicedPinnedHost&) = delete;
    SlicedPinnedHost& operator=(const SlicedPinnedHost&) = delete;
    SlicedPinnedHost(SlicedPinnedHost&& other) noexcept = default;
    SlicedPinnedHost& operator=(SlicedPinnedHost&& other) noexcept = default;

    std::size_t slice_count() const noexcept { return slices_.size(); }
    std::size_t total_bytes() const noexcept { return total_bytes_; }
    std::size_t slice_bytes() const noexcept { return slice_bytes_; }
    bool empty() const noexcept { return slices_.empty(); }
    explicit operator bool() const noexcept { return !slices_.empty(); }

    const PinnedHost& slice(std::size_t idx) const { return slices_.at(idx); }
    PinnedHost& slice(std::size_t idx) { return slices_.at(idx); }
    std::byte* slice_data(std::size_t idx) const { return slices_.at(idx).data(); }
    void* slice_device_ptr(std::size_t idx) const { return slices_.at(idx).device_ptr(); }
    void reset() noexcept {
        slices_.clear();
        total_bytes_ = 0;
        slice_bytes_ = 0;
    }

  private:
    friend std::optional<SlicedPinnedHost> try_pin_sliced(std::size_t, std::size_t, std::size_t,
                                                          std::string*, const char*);

    std::vector<PinnedHost> slices_;
    std::size_t total_bytes_ = 0;
    std::size_t slice_bytes_ = 0;
};

std::optional<PinnedHost> try_pin(std::size_t bytes, std::size_t headroom_bytes = 0,
                                  std::string* error_out = nullptr,
                                  const char* perf_key = "host_pin_pageable");
std::optional<SlicedPinnedHost> try_pin_sliced(
    std::size_t total_bytes, std::size_t slice_bytes = SlicedPinnedHost::k_default_slice_bytes,
    std::size_t headroom_bytes = 0, std::string* error_out = nullptr,
    const char* perf_key = "host_pin_pageable");
std::optional<MappedHost> try_map(std::size_t bytes, std::size_t headroom_bytes = 0);
std::size_t available_ram_above_floor(std::size_t floor_bytes = 0) noexcept;

}  // namespace seppia::cuda

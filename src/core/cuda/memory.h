#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace seppia::cuda {

inline constexpr std::size_t k_default_pin_headroom_bytes = std::size_t{256} << 20;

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
    void copy_to_host_async(void* dst, std::size_t count_bytes, Stream stream,
                            std::size_t offset_bytes = 0) const;
    void copy_from_device_async(const void* src, std::size_t count_bytes, Stream stream,
                                std::size_t offset_bytes = 0);

    void* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void* release() noexcept;
    void reset() noexcept;

  private:
    void require_range(std::size_t offset_bytes, std::size_t count_bytes, const char* op) const;

    void* data_ = nullptr;
    std::size_t bytes_ = 0;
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

    bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0,
             const char* perf_key = "host_pin_pageable");
    void unpin() noexcept;

    std::byte* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }
    bool is_pinned() const noexcept { return is_pinned_; }
    std::size_t pinned_offset_bytes() const noexcept {
        return is_pinned_ ? static_cast<std::size_t>(pinned_base_ - data_) : 0;
    }
    std::size_t pinned_bytes() const noexcept { return is_pinned_ ? pinned_bytes_ : 0; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    enum class Backing : uint8_t {
        none = 0,
        hugepage,
        aligned,
    };
    struct UnpinnedTag {};

    PinnedHost(std::size_t bytes, UnpinnedTag);

    std::byte* data_ = nullptr;
    std::byte* pinned_base_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t pinned_bytes_ = 0;
    Backing backing_ = Backing::none;
    bool is_pinned_ = false;
};

class MappedHost {
  public:
    MappedHost() noexcept = default;
    explicit MappedHost(std::size_t bytes);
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
};

std::optional<PinnedHost> try_pin(std::size_t bytes,
                                  std::size_t headroom_bytes = k_default_pin_headroom_bytes);
std::optional<MappedHost> try_map(std::size_t bytes,
                                  std::size_t headroom_bytes = k_default_pin_headroom_bytes);

}  // namespace seppia::cuda

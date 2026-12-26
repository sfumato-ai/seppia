#pragma once

#include "core/dma_batch.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>

namespace seppia::cuda {

enum class DmaPtrKind : uint8_t {
    unregistered = 0,
    host_registered = 1,
    device = 2,
    managed = 3,
    unknown = 4,
};

struct DmaPtrAttrs {
    DmaPtrKind kind = DmaPtrKind::unknown;
    void* device_ptr = nullptr;
};

struct DmaAliasOps {
    int (*get_device)(void* user) noexcept = nullptr;
    int (*can_use_host_ptr)(int device, void* user) noexcept = nullptr;
    DmaPtrAttrs (*query_ptr)(const void* ptr, void* user) noexcept = nullptr;
    void* user = nullptr;
};

struct DmaResolvedWave {
    std::array<void*, DmaBatch::k_max_wave_ops> dsts{};
    std::array<const void*, DmaBatch::k_max_wave_ops> srcs{};
    std::array<std::size_t, DmaBatch::k_max_wave_ops> sizes{};
    std::size_t count = 0;
    std::size_t next_offset = 0;
    bool saw_pageable_src = false;
    bool saw_pageable_dst = false;
};

class DmaDeviceAliasCache {
  public:
    static constexpr int k_max_devices = 64;

    DmaDeviceAliasCache() noexcept { reset(); }

    DmaDeviceAliasCache(const DmaDeviceAliasCache&) = delete;
    DmaDeviceAliasCache& operator=(const DmaDeviceAliasCache&) = delete;

    void reset() noexcept;
    bool needs_device_alias(const DmaAliasOps& ops) noexcept;

  private:
    std::mutex mu_;
    std::array<std::atomic<int8_t>, k_max_devices> state_{};
};

void* resolve_dma_operand(void* ptr, bool needs_alias, const DmaAliasOps& ops,
                          bool* is_pageable_out = nullptr) noexcept;
const void* resolve_dma_operand(const void* ptr, bool needs_alias, const DmaAliasOps& ops,
                                bool* is_pageable_out = nullptr) noexcept;

DmaResolvedWave build_dma_wave(std::span<const DmaCopy> ops, std::size_t start_offset,
                               bool needs_alias, const DmaAliasOps& alias_ops) noexcept;

}  // namespace seppia::cuda

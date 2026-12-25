#pragma once

#include "core/admission.h"

#include <cstddef>
#include <optional>

namespace seppia::cuda {

struct DeviceVramInfo {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
};

DeviceVramInfo device_vram_info(int device = -1);
std::optional<DeviceVramInfo> try_device_vram_info(int device = -1) noexcept;
std::optional<DeviceVramInfo> telemetry_vram_info(int device = -1) noexcept;
std::size_t available_vram_above_floor(int device, std::size_t floor_bytes);
std::optional<std::size_t> try_available_vram_above_floor(int device = -1,
                                                          std::size_t floor_bytes = 0) noexcept;
std::size_t available_ram_above_floor(std::size_t floor_bytes = 0) noexcept;
std::size_t graph_pool_reserved_bytes(int device = -1) noexcept;
std::optional<std::size_t> nvml_free_bytes(int device);
std::optional<std::size_t> process_usage_bytes(int device);
admission::Ledger& memory_ledger();
std::optional<admission::Reading> observe_memory(const admission::Limit& limit);
std::size_t refresh_host_memory();

}  // namespace seppia::cuda

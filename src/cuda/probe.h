#pragma once

#include "mem/admission.h"

#include <cstddef>
#include <optional>

namespace seppia::cuda {

namespace detail {
bool l2_hints_enabled() noexcept;
int cuda_toolkit_version() noexcept;
bool supports_default_mempool(int device) noexcept;
}  // namespace detail

inline bool l2_hints_enabled() noexcept { return detail::l2_hints_enabled(); }
inline int cuda_toolkit_version() noexcept { return detail::cuda_toolkit_version(); }

struct DeviceVramInfo {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
};

DeviceVramInfo device_vram_info(int device = -1);
std::optional<DeviceVramInfo> try_device_vram_info(int device = -1) noexcept;
std::size_t available_vram_above_floor(int device, std::size_t floor_bytes);
std::optional<std::size_t> try_available_vram_above_floor(int device = -1,
                                                          std::size_t floor_bytes = 0) noexcept;
std::size_t available_ram_above_floor(std::size_t floor_bytes = 0) noexcept;
std::size_t graph_pool_reserved_bytes(int device = -1) noexcept;
std::optional<std::size_t> nvml_free_bytes(int device);
std::optional<std::size_t> process_usage_bytes(int device);
void snapshot_external_vram_baseline(int device) noexcept;
mem::Ledger& memory_ledger();
std::optional<mem::Reading> observe_memory(const mem::Limit& limit);
std::size_t refresh_host_memory();

}  // namespace seppia::cuda

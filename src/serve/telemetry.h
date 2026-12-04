#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace seppia::serve::telemetry {

struct GpuMetrics {
    std::optional<int> util_pct;
    std::optional<double> power_w;
    std::optional<double> power_limit_w;
    std::optional<int> temp_c;
};

struct SystemMetrics {
    std::string cpu_name;
    std::optional<double> cpu_pct;
    uint64_t ram_used_bytes = 0;
    uint64_t ram_total_bytes = 0;
    uint64_t swap_used_bytes = 0;
    uint64_t swap_total_bytes = 0;
};

struct Snapshot {
    GpuMetrics gpu;
    SystemMetrics system;
};

Snapshot sample();

}  // namespace seppia::serve::telemetry

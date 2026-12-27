#pragma once

#include "core/admission.h"
#include "core/os.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace seppia::cuda {

struct DeviceObservationInput {
    std::size_t reported_free_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t owned_bytes = 0;
    std::optional<std::size_t> nvml_process_usage_bytes{};
    std::optional<std::size_t> external_baseline_used_bytes{};
    std::size_t graph_pool_reserved_bytes = 0;
    std::size_t default_mempool_reserved_bytes = 0;
    bool is_unified_memory = false;
    std::size_t host_total_ram_bytes = 0;
};

admission::Reading observe_device_reading(const DeviceObservationInput& in) noexcept;

constexpr bool nvml_available_status(int nvml_status) noexcept {
    return nvml_status == 0;
}

enum class PinStatus : uint8_t {
    ok = 0,
    exhausted = 1,
    unavailable = 2,
    error = 3,
};

constexpr PinStatus classify_pin_status(int cuda_error_code,
                                        bool device_healthy = false) noexcept {
    switch (cuda_error_code) {
        case 0:
            return PinStatus::ok;
        case 2:
            return PinStatus::exhausted;
        case 304:
            return device_healthy ? PinStatus::exhausted : PinStatus::error;
        case 35:
        case 100:
        case 801:
            return PinStatus::unavailable;
        default:
            return PinStatus::error;
    }
}

enum class VmmErrorKind : uint8_t {
    ok = 0,
    exhausted = 1,
    unsupported = 2,
    error = 3,
};

constexpr VmmErrorKind classify_vmm_error(int cu_result_code,
                                          bool device_healthy = false) noexcept {
    switch (cu_result_code) {
        case 0:
            return VmmErrorKind::ok;
        case 2:
            return VmmErrorKind::exhausted;
        case 304:
            return device_healthy ? VmmErrorKind::exhausted : VmmErrorKind::error;
        case 801:
            return VmmErrorKind::unsupported;
        default:
            return VmmErrorKind::error;
    }
}

constexpr bool is_fatal_cuda_error_code(int cuda_error_code) noexcept {
    switch (cuda_error_code) {
        case 3:
        case 4:
        case 35:
        case 46:
        case 100:
        case 127:
        case 201:
        case 214:
        case 700:
        case 702:
        case 709:
        case 710:
        case 714:
        case 715:
        case 716:
        case 717:
        case 718:
        case 719:
        case 802:
        case 803:
        case 805:
        case 806:
        case 807:
        case 808:
        case 809:
        case 810:
        case 999:
            return true;
        default:
            return false;
    }
}

}  // namespace seppia::cuda

namespace seppia::admission {

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes = 0) noexcept;

}  // namespace seppia::admission

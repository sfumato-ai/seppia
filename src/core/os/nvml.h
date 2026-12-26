#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace seppia::os {

using NvmlDevice = void*;
using NvmlReturn = int;

inline constexpr NvmlReturn k_nvml_success = 0;
inline constexpr NvmlReturn k_nvml_err_uninitialized = 1;
inline constexpr NvmlReturn k_nvml_err_invalid_argument = 2;
inline constexpr NvmlReturn k_nvml_err_not_supported = 3;
inline constexpr NvmlReturn k_nvml_err_no_permission = 4;
inline constexpr NvmlReturn k_nvml_err_not_found = 6;
inline constexpr NvmlReturn k_nvml_err_insufficient_size = 7;
inline constexpr NvmlReturn k_nvml_err_driver_not_loaded = 9;
inline constexpr NvmlReturn k_nvml_err_gpu_is_lost = 15;
inline constexpr NvmlReturn k_nvml_err_reset_required = 16;
inline constexpr NvmlReturn k_nvml_err_unknown = 999;

inline constexpr unsigned int k_nvml_temperature_gpu = 0;
inline constexpr unsigned int k_nvml_ecc_corrected = 0;
inline constexpr unsigned int k_nvml_ecc_uncorrected = 1;
inline constexpr unsigned int k_nvml_volatile_ecc = 0;

constexpr bool is_nvml_tdr_fault(NvmlReturn status) noexcept {
    return status == k_nvml_err_gpu_is_lost || status == k_nvml_err_reset_required;
}

struct NvmlMemory {
    unsigned long long total = 0;
    unsigned long long free = 0;
    unsigned long long used = 0;
};
static_assert(sizeof(NvmlMemory) == 24);

struct NvmlProcessInfo {
    unsigned int pid = 0;
    unsigned long long used_gpu_memory = 0;
    [[maybe_unused]] unsigned int gpu_instance_id = 0;  // dead-wiring-ok: nvml-abi-layout
    [[maybe_unused]] unsigned int compute_instance_id = 0;  // dead-wiring-ok: nvml-abi-layout
};
static_assert(sizeof(NvmlProcessInfo) == 24);

struct NvmlUtilization {
    unsigned int gpu = 0;
    unsigned int memory = 0;
};
static_assert(sizeof(NvmlUtilization) == 8);

struct NvmlOps {
    NvmlReturn (*init)() = nullptr;
    NvmlReturn (*device_count)(unsigned int*) = nullptr;
    NvmlReturn (*device_by_index)(unsigned int, NvmlDevice*) = nullptr;
    NvmlReturn (*device_by_uuid)(const char*, NvmlDevice*) = nullptr;
    NvmlReturn (*device_by_pci)(const char*, NvmlDevice*) = nullptr;
    NvmlReturn (*memory_info)(NvmlDevice, NvmlMemory*) = nullptr;
    NvmlReturn (*compute_running_processes)(NvmlDevice, unsigned int*, NvmlProcessInfo*) = nullptr;
    NvmlReturn (*graphics_running_processes)(NvmlDevice, unsigned int*, NvmlProcessInfo*) = nullptr;
    NvmlReturn (*utilization_rates)(NvmlDevice, NvmlUtilization*) = nullptr;
    NvmlReturn (*power_usage)(NvmlDevice, unsigned int*) = nullptr;
    NvmlReturn (*power_limit)(NvmlDevice, unsigned int*) = nullptr;
    NvmlReturn (*temperature)(NvmlDevice, unsigned int, unsigned int*) = nullptr;
    NvmlReturn (*total_ecc_errors)(NvmlDevice, unsigned int, unsigned int,
                                   unsigned long long*) = nullptr;
    NvmlReturn (*clocks_throttle_reasons)(NvmlDevice, unsigned long long*) = nullptr;
};
static_assert(std::is_trivially_copyable_v<NvmlOps>);

class NvmlClient {
  public:
    explicit NvmlClient(NvmlOps ops, bool notify_telemetry = false) noexcept;

    NvmlClient(const NvmlClient&) = delete;
    NvmlClient& operator=(const NvmlClient&) = delete;
    NvmlClient(NvmlClient&&) = delete;
    NvmlClient& operator=(NvmlClient&&) = delete;

    static NvmlOps load_system_ops() noexcept;

    bool is_ready() const noexcept { return init_ok_ && !is_faulted(); }
    bool is_faulted() const noexcept { return faulted_.load(std::memory_order_acquire); }
    NvmlReturn last_fault_status() const noexcept {  // dead-wiring-ok: test-hook
        return fault_status_.load(std::memory_order_acquire);
    }

    bool has_device_by_pci() const noexcept { return is_ready() && ops_.device_by_pci != nullptr; }
    bool has_device_by_index() const noexcept {
        return is_ready() && ops_.device_by_index != nullptr;
    }
    bool has_device_by_uuid() const noexcept { return is_ready() && ops_.device_by_uuid != nullptr; }
    bool has_device_count() const noexcept { return is_ready() && ops_.device_count != nullptr; }
    bool has_memory_info() const noexcept { return is_ready() && ops_.memory_info != nullptr; }
    bool has_compute_running_processes() const noexcept {
        return is_ready() && ops_.compute_running_processes != nullptr;
    }
    bool has_graphics_running_processes() const noexcept {
        return is_ready() && ops_.graphics_running_processes != nullptr;
    }
    bool has_utilization_rates() const noexcept {
        return is_ready() && ops_.utilization_rates != nullptr;
    }
    bool has_power_usage() const noexcept { return is_ready() && ops_.power_usage != nullptr; }
    bool has_power_limit() const noexcept { return is_ready() && ops_.power_limit != nullptr; }
    bool has_temperature() const noexcept { return is_ready() && ops_.temperature != nullptr; }
    bool has_total_ecc_errors() const noexcept {
        return is_ready() && ops_.total_ecc_errors != nullptr;
    }
    bool has_clocks_throttle_reasons() const noexcept {
        return is_ready() && ops_.clocks_throttle_reasons != nullptr;
    }

    NvmlReturn device_count(unsigned int* out) const noexcept;
    NvmlReturn device_by_index(unsigned int index, NvmlDevice* out) const noexcept;
    NvmlReturn device_by_uuid(const char* uuid, NvmlDevice* out) const noexcept;
    NvmlReturn device_by_pci(const char* pci_bus_id, NvmlDevice* out) const noexcept;
    NvmlDevice lookup_device(const char* pci_bus_id, const char* uuid,
                             unsigned int index,
                             bool allow_index_fallback = true) const noexcept;
    NvmlReturn memory_info(NvmlDevice dev, NvmlMemory* out) const noexcept;
    NvmlReturn compute_running_processes(NvmlDevice dev, unsigned int* count,
                                         NvmlProcessInfo* out) const noexcept;
    NvmlReturn graphics_running_processes(NvmlDevice dev, unsigned int* count,
                                          NvmlProcessInfo* out) const noexcept;
    std::optional<std::size_t> process_usage_bytes(NvmlDevice dev, uint64_t pid,
                                                   std::size_t min_owned_bytes = 0) const;
    void note_unavailable(NvmlReturn status) const noexcept;
    NvmlReturn utilization_rates(NvmlDevice dev, NvmlUtilization* out) const noexcept;
    NvmlReturn power_usage(NvmlDevice dev, unsigned int* mw_out) const noexcept;
    NvmlReturn power_limit(NvmlDevice dev, unsigned int* mw_out) const noexcept;
    NvmlReturn temperature(NvmlDevice dev, unsigned int sensor,
                           unsigned int* temp_c_out) const noexcept;
    NvmlReturn total_ecc_errors(NvmlDevice dev, unsigned int error_type, unsigned int counter_type,
                                unsigned long long* count_out) const noexcept;
    NvmlReturn clocks_throttle_reasons(NvmlDevice dev,
                                       unsigned long long* mask_out) const noexcept;

  private:
    template <class Fn, class... Args>
    NvmlReturn guard_call(Fn fn, Args... args) const noexcept;
    void trip_fault_latch(NvmlReturn status, bool seh_fault) const noexcept;

    NvmlOps ops_{};
    bool init_ok_ = false;
    bool notify_telemetry_ = false;
    mutable std::atomic<bool> faulted_{false};
    mutable std::atomic<NvmlReturn> fault_status_{k_nvml_success};
    mutable std::atomic<bool> unavailable_noted_{false};
};

constexpr bool nvml_index_fallback_safe(bool has_cuda_visible_devices, bool pci_bus_id_order,
                                        unsigned int nvml_device_count,
                                        unsigned int index) noexcept {
    if (has_cuda_visible_devices) return false;
    if (nvml_device_count <= 1u) return index == 0u;
    return pci_bus_id_order && index < nvml_device_count;
}

const NvmlClient& nvml_client() noexcept;

}  // namespace seppia::os

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace seppia::cuda::nvml {

using Handle = void*;
using Status = int;

inline constexpr Status k_success = 0;
inline constexpr Status k_err_uninitialized = 1;
inline constexpr Status k_err_invalid_argument = 2;
inline constexpr Status k_err_not_supported = 3;
inline constexpr Status k_err_no_permission = 4;
inline constexpr Status k_err_not_found = 6;
inline constexpr Status k_err_insufficient_size = 7;
inline constexpr Status k_err_driver_not_loaded = 9;
inline constexpr Status k_err_gpu_is_lost = 15;
inline constexpr Status k_err_reset_required = 16;
inline constexpr Status k_err_unknown = 999;

inline constexpr unsigned int k_temperature_gpu = 0;
inline constexpr unsigned int k_ecc_corrected = 0;
inline constexpr unsigned int k_ecc_uncorrected = 1;
inline constexpr unsigned int k_volatile_ecc = 0;

constexpr bool is_tdr_fault(Status status) noexcept {
    return status == k_err_gpu_is_lost || status == k_err_reset_required;
}

struct Memory {
    unsigned long long total = 0;
    unsigned long long free = 0;
    unsigned long long used = 0;
};
static_assert(sizeof(Memory) == 24);

struct ProcessInfo {
    unsigned int pid = 0;
    unsigned long long used_gpu_memory = 0;
    [[maybe_unused]] unsigned int gpu_instance_id = 0;  // dead-wiring-ok: nvml-abi-layout
    [[maybe_unused]] unsigned int compute_instance_id = 0;  // dead-wiring-ok: nvml-abi-layout
};
static_assert(sizeof(ProcessInfo) == 24);

struct Utilization {
    unsigned int gpu = 0;
    unsigned int memory = 0;
};
static_assert(sizeof(Utilization) == 8);

struct Api {
    Status (*init)() = nullptr;
    Status (*device_count)(unsigned int*) = nullptr;
    Status (*device_by_index)(unsigned int, Handle*) = nullptr;
    Status (*device_by_uuid)(const char*, Handle*) = nullptr;
    Status (*device_by_pci)(const char*, Handle*) = nullptr;
    Status (*memory_info)(Handle, Memory*) = nullptr;
    Status (*compute_running_processes)(Handle, unsigned int*, ProcessInfo*) = nullptr;
    Status (*graphics_running_processes)(Handle, unsigned int*, ProcessInfo*) = nullptr;
    Status (*utilization_rates)(Handle, Utilization*) = nullptr;
    Status (*power_usage)(Handle, unsigned int*) = nullptr;
    Status (*power_limit)(Handle, unsigned int*) = nullptr;
    Status (*temperature)(Handle, unsigned int, unsigned int*) = nullptr;
    Status (*total_ecc_errors)(Handle, unsigned int, unsigned int,
                               unsigned long long*) = nullptr;
    Status (*clocks_throttle_reasons)(Handle, unsigned long long*) = nullptr;
};
static_assert(std::is_trivially_copyable_v<Api>);

class Client {
  public:
    explicit Client(Api api, bool notify_telemetry = false) noexcept;

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    Client(Client&&) = delete;
    Client& operator=(Client&&) = delete;

    static Api load_system_api() noexcept;

    bool is_ready() const noexcept { return init_ok_ && !is_faulted(); }
    bool is_faulted() const noexcept { return faulted_.load(std::memory_order_acquire); }
    Status last_fault_status() const noexcept {  // dead-wiring-ok: test-hook
        return fault_status_.load(std::memory_order_acquire);
    }

    bool has_device_by_pci() const noexcept { return is_ready() && api_.device_by_pci != nullptr; }
    bool has_device_by_index() const noexcept {
        return is_ready() && api_.device_by_index != nullptr;
    }
    bool has_device_by_uuid() const noexcept { return is_ready() && api_.device_by_uuid != nullptr; }
    bool has_device_count() const noexcept { return is_ready() && api_.device_count != nullptr; }
    bool has_memory_info() const noexcept { return is_ready() && api_.memory_info != nullptr; }
    bool has_compute_running_processes() const noexcept {
        return is_ready() && api_.compute_running_processes != nullptr;
    }
    bool has_graphics_running_processes() const noexcept {
        return is_ready() && api_.graphics_running_processes != nullptr;
    }
    bool has_utilization_rates() const noexcept {
        return is_ready() && api_.utilization_rates != nullptr;
    }
    bool has_power_usage() const noexcept { return is_ready() && api_.power_usage != nullptr; }
    bool has_power_limit() const noexcept { return is_ready() && api_.power_limit != nullptr; }
    bool has_temperature() const noexcept { return is_ready() && api_.temperature != nullptr; }
    bool has_total_ecc_errors() const noexcept {
        return is_ready() && api_.total_ecc_errors != nullptr;
    }
    bool has_clocks_throttle_reasons() const noexcept {
        return is_ready() && api_.clocks_throttle_reasons != nullptr;
    }

    Status device_count(unsigned int* out) const noexcept;
    Status device_by_index(unsigned int index, Handle* out) const noexcept;
    Status device_by_uuid(const char* uuid, Handle* out) const noexcept;
    Status device_by_pci(const char* pci_bus_id, Handle* out) const noexcept;
    Handle lookup_device(const char* pci_bus_id, const char* uuid, unsigned int index,
                         bool allow_index_fallback = true) const noexcept;
    Status memory_info(Handle dev, Memory* out) const noexcept;
    Status compute_running_processes(Handle dev, unsigned int* count,
                                     ProcessInfo* out) const noexcept;
    Status graphics_running_processes(Handle dev, unsigned int* count,
                                      ProcessInfo* out) const noexcept;
    std::optional<std::size_t> process_usage_bytes(Handle dev, uint64_t pid,
                                                   std::size_t min_owned_bytes = 0) const;
    void note_unavailable(Status status) const noexcept;
    Status utilization_rates(Handle dev, Utilization* out) const noexcept;
    Status power_usage(Handle dev, unsigned int* mw_out) const noexcept;
    Status power_limit(Handle dev, unsigned int* mw_out) const noexcept;
    Status temperature(Handle dev, unsigned int sensor, unsigned int* temp_c_out) const noexcept;
    Status total_ecc_errors(Handle dev, unsigned int error_type, unsigned int counter_type,
                            unsigned long long* count_out) const noexcept;
    Status clocks_throttle_reasons(Handle dev, unsigned long long* mask_out) const noexcept;

  private:
    template <class Fn, class... Args>
    Status call_guarded(Fn fn, Args... args) const noexcept;
    void trip_fault_latch(Status status, bool seh_fault) const noexcept;

    Api api_{};
    bool init_ok_ = false;
    bool notify_telemetry_ = false;
    mutable std::atomic<bool> faulted_{false};
    mutable std::atomic<Status> fault_status_{k_success};
    mutable std::atomic<bool> unavailable_noted_{false};
};

constexpr bool index_fallback_safe(bool has_cuda_visible_devices, bool pci_bus_id_order,
                                   unsigned int device_count, unsigned int index) noexcept {
    if (has_cuda_visible_devices) return false;
    if (device_count <= 1u) return index == 0u;
    return pci_bus_id_order && index < device_count;
}

const Client& client() noexcept;

}  // namespace seppia::cuda::nvml

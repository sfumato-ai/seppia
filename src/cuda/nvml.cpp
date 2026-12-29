#include "cuda/nvml.h"

#include "core/checked.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "cuda/error.h"

#include <algorithm>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace seppia::cuda::nvml {
namespace {

template <class Fn, class... Args>
Status invoke_seh(Fn fn, bool* faulted_out, Args... args) noexcept {
    struct CallBox {
        Fn fn;
        std::tuple<Args...> args;
    } box{fn, std::tuple<Args...>(args...)};
    auto thunk = +[](void* p) noexcept -> int {
        auto* b = static_cast<CallBox*>(p);
        return std::apply(b->fn, b->args);
    };
    return os::invoke_seh_guarded(thunk, &box, faulted_out, k_err_gpu_is_lost);
}

template <class Fn>
bool load_sym(void* lib, Fn& fn, const char* symbol) noexcept {
    fn = reinterpret_cast<Fn>(os::library_symbol(lib, symbol));
    return fn != nullptr;
}

}  // namespace

Api Client::load_system_api() noexcept {
    Api api{};
    void* lib = os::load_nvml_library();
    if (!lib) return api;
    if (!load_sym(lib, api.init, "nvmlInit_v2")) {
        (void)load_sym(lib, api.init, "nvmlInit");
    }
    if (!api.init) return Api{};
    if (!load_sym(lib, api.device_count, "nvmlDeviceGetCount_v2")) {
        (void)load_sym(lib, api.device_count, "nvmlDeviceGetCount");
    }
    if (!load_sym(lib, api.device_by_index, "nvmlDeviceGetHandleByIndex_v2")) {
        (void)load_sym(lib, api.device_by_index, "nvmlDeviceGetHandleByIndex");
    }
    (void)load_sym(lib, api.device_by_uuid, "nvmlDeviceGetHandleByUUID");
    if (!load_sym(lib, api.device_by_pci, "nvmlDeviceGetHandleByPciBusId_v2")) {
        (void)load_sym(lib, api.device_by_pci, "nvmlDeviceGetHandleByPciBusId");
    }
    (void)load_sym(lib, api.memory_info, "nvmlDeviceGetMemoryInfo");
    if (!load_sym(lib, api.compute_running_processes, "nvmlDeviceGetComputeRunningProcesses_v3")) {
        (void)load_sym(lib, api.compute_running_processes,
                       "nvmlDeviceGetComputeRunningProcesses_v2");
    }
    if (!load_sym(lib, api.graphics_running_processes,
                  "nvmlDeviceGetGraphicsRunningProcesses_v3")) {
        (void)load_sym(lib, api.graphics_running_processes,
                       "nvmlDeviceGetGraphicsRunningProcesses_v2");
    }
    (void)load_sym(lib, api.utilization_rates, "nvmlDeviceGetUtilizationRates");
    (void)load_sym(lib, api.power_usage, "nvmlDeviceGetPowerUsage");
    if (!load_sym(lib, api.power_limit, "nvmlDeviceGetEnforcedPowerLimit")) {
        (void)load_sym(lib, api.power_limit, "nvmlDeviceGetPowerManagementLimit");
    }
    (void)load_sym(lib, api.temperature, "nvmlDeviceGetTemperature");
    (void)load_sym(lib, api.total_ecc_errors, "nvmlDeviceGetTotalEccErrors");
    (void)load_sym(lib, api.clocks_throttle_reasons, "nvmlDeviceGetCurrentClocksThrottleReasons");
    return api;
}

Client::Client(Api api, bool notify_telemetry) noexcept
    : api_(api), notify_telemetry_(notify_telemetry) {
    if (!api_.init) return;
    bool seh_fault = false;
    const Status rc = invoke_seh(api_.init, &seh_fault);
    if (seh_fault || is_tdr_fault(rc)) {
        trip_fault_latch(rc, seh_fault);
        return;
    }
    init_ok_ = (rc == k_success);
}

void Client::trip_fault_latch(Status status, bool seh_fault) const noexcept {
    fault_status_.store(status, std::memory_order_release);
    if (faulted_.exchange(true, std::memory_order_acq_rel)) return;
    if (!notify_telemetry_) return;
    try {
        const std::string detail =
            seh_fault ? "access violation in nvml.dll (TDR); NVML disabled"
                      : ("NVML GPU lost/reset (status " + std::to_string(status) +
                         "); NVML disabled");
        log::warn("nvml: " + detail);
        perf::state().note("nvml_tdr_fault", detail.c_str());
    } catch (...) {
    }
}

template <class Fn, class... Args>
Status Client::call_guarded(Fn fn, Args... args) const noexcept {
    if (faulted_.load(std::memory_order_acquire)) return k_err_gpu_is_lost;
    if (!init_ok_ || fn == nullptr) return k_err_not_supported;
    bool seh_fault = false;
    const Status rc = invoke_seh(fn, &seh_fault, args...);
    if (seh_fault || is_tdr_fault(rc)) {
        trip_fault_latch(rc, seh_fault);
        return k_err_gpu_is_lost;
    }
    return rc;
}

Status Client::device_count(unsigned int* out) const noexcept {
    return call_guarded(api_.device_count, out);
}

Status Client::device_by_index(unsigned int index, Handle* out) const noexcept {
    return call_guarded(api_.device_by_index, index, out);
}

Status Client::device_by_uuid(const char* uuid, Handle* out) const noexcept {
    return call_guarded(api_.device_by_uuid, uuid, out);
}

void Client::note_unavailable(Status status) const noexcept {
    if (!notify_telemetry_ || is_tdr_fault(status)) return;
    if (unavailable_noted_.exchange(true, std::memory_order_acq_rel)) return;
    try {
        const std::string detail =
            "NVML query unavailable (status " + std::to_string(int(status)) + ")";
        perf::state().note("nvml_unavailable", detail.c_str());
    } catch (...) {
    }
}

Status Client::device_by_pci(const char* pci_bus_id, Handle* out) const noexcept {
    return call_guarded(api_.device_by_pci, pci_bus_id, out);
}

Handle Client::lookup_device(const char* pci_bus_id, const char* uuid, unsigned int index,
                             bool allow_index_fallback) const noexcept {
    if (!is_ready()) return nullptr;
    Status last_rc = k_err_not_supported;
    if (pci_bus_id != nullptr && *pci_bus_id != '\0' && has_device_by_pci()) {
        Handle dev = nullptr;
        last_rc = device_by_pci(pci_bus_id, &dev);
        if (nvml_available_status(last_rc) && dev != nullptr) return dev;
        if (is_faulted()) return nullptr;
    }
    if (uuid != nullptr && *uuid != '\0' && has_device_by_uuid()) {
        Handle dev = nullptr;
        last_rc = device_by_uuid(uuid, &dev);
        if (nvml_available_status(last_rc) && dev != nullptr) return dev;
        if (is_faulted()) return nullptr;
    }
    if (allow_index_fallback && has_device_by_index()) {
        Handle dev = nullptr;
        last_rc = device_by_index(index, &dev);
        if (nvml_available_status(last_rc) && dev != nullptr) return dev;
        if (is_faulted()) return nullptr;
    }
    if (!nvml_available_status(last_rc)) note_unavailable(last_rc);
    return nullptr;
}

Status Client::memory_info(Handle dev, Memory* out) const noexcept {
    return call_guarded(api_.memory_info, dev, out);
}

Status Client::compute_running_processes(Handle dev, unsigned int* count,
                                         ProcessInfo* out) const noexcept {
    return call_guarded(api_.compute_running_processes, dev, count, out);
}

Status Client::graphics_running_processes(Handle dev, unsigned int* count,
                                          ProcessInfo* out) const noexcept {
    return call_guarded(api_.graphics_running_processes, dev, count, out);
}

std::optional<std::size_t> Client::process_usage_bytes(Handle dev, uint64_t pid,
                                                       std::size_t min_owned_bytes) const {
    if (!has_compute_running_processes() && !has_graphics_running_processes()) return std::nullopt;
    constexpr unsigned long long k_used_memory_na =
        std::numeric_limits<unsigned long long>::max();
    std::optional<std::size_t> max_usage;
    std::optional<std::size_t> single_compute_usage;
    std::size_t compute_valid_count = 0;
    auto scan_list = [&](auto query_fn, bool is_compute) {
        constexpr int k_max_attempts = 8;
        constexpr unsigned int k_max_process_entries = 65536u;
        std::vector<ProcessInfo> entries;
        for (int attempt = 0; attempt < k_max_attempts; ++attempt) {
            unsigned int count = checked::narrow<unsigned int>(entries.size());
            const Status status = query_fn(&count, entries.empty() ? nullptr : entries.data());
            if (status == k_err_insufficient_size) {
                if (count <= entries.size() || count > k_max_process_entries ||
                    attempt + 1 == k_max_attempts) {
                    note_unavailable(status);
                    return;
                }
                entries.resize(count);
                continue;
            }
            if (!nvml_available_status(status)) {
                note_unavailable(status);
                return;
            }
            if (count > entries.size()) {
                note_unavailable(k_err_unknown);
                return;
            }
            entries.resize(count);
            break;
        }
        for (const ProcessInfo& entry : entries) {
            if (entry.used_gpu_memory == k_used_memory_na) continue;
            const auto bytes = checked::narrow<std::size_t>(entry.used_gpu_memory);
            if (is_compute) {
                ++compute_valid_count;
                single_compute_usage = bytes;
            }
            if (static_cast<uint64_t>(entry.pid) != pid) continue;
            max_usage = max_usage ? std::max(*max_usage, bytes) : bytes;
        }
    };
    if (has_compute_running_processes()) {
        scan_list(
            [&](unsigned int* count, ProcessInfo* out) noexcept {
                return compute_running_processes(dev, count, out);
            },
            true);
    }
    if (has_graphics_running_processes()) {
        scan_list(
            [&](unsigned int* count, ProcessInfo* out) noexcept {
                return graphics_running_processes(dev, count, out);
            },
            false);
    }
    if (is_faulted()) return std::nullopt;
    if (!max_usage && min_owned_bytes > 0 && compute_valid_count == 1 && single_compute_usage &&
        *single_compute_usage >= min_owned_bytes) {
        return single_compute_usage;
    }
    return max_usage;
}

Status Client::utilization_rates(Handle dev, Utilization* out) const noexcept {
    return call_guarded(api_.utilization_rates, dev, out);
}

Status Client::power_usage(Handle dev, unsigned int* mw_out) const noexcept {
    return call_guarded(api_.power_usage, dev, mw_out);
}

Status Client::power_limit(Handle dev, unsigned int* mw_out) const noexcept {
    return call_guarded(api_.power_limit, dev, mw_out);
}

Status Client::temperature(Handle dev, unsigned int sensor,
                           unsigned int* temp_c_out) const noexcept {
    return call_guarded(api_.temperature, dev, sensor, temp_c_out);
}

Status Client::total_ecc_errors(Handle dev, unsigned int error_type, unsigned int counter_type,
                                unsigned long long* count_out) const noexcept {
    return call_guarded(api_.total_ecc_errors, dev, error_type, counter_type, count_out);
}

Status Client::clocks_throttle_reasons(Handle dev, unsigned long long* mask_out) const noexcept {
    return call_guarded(api_.clocks_throttle_reasons, dev, mask_out);
}

const Client& client() noexcept {
    static const Client instance(Client::load_system_api(), true);
    return instance;
}

}  // namespace seppia::cuda::nvml

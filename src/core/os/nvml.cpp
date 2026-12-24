#include "core/os/nvml.h"

#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"

#include <string>

#if defined(_MSC_VER)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace seppia::os {
namespace {

#if defined(_MSC_VER)
int nvml_seh_filter(unsigned long code) noexcept {
    return (code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR)
               ? EXCEPTION_EXECUTE_HANDLER
               : EXCEPTION_CONTINUE_SEARCH;
}

template <class Fn, class... Args>
__declspec(noinline) NvmlReturn invoke_nvml_seh(Fn fn, bool* faulted_out, Args... args) noexcept {
    __try {
        return fn(args...);
    } __except (nvml_seh_filter(GetExceptionCode())) {
        *faulted_out = true;
        return k_nvml_err_gpu_is_lost;
    }
}
#else
template <class Fn, class... Args>
NvmlReturn invoke_nvml_seh(Fn fn, bool* faulted_out, Args... args) noexcept {
    (void)faulted_out;
    return fn(args...);
}
#endif

template <class Fn>
bool load_sym(void* lib, Fn& fn, const char* symbol) noexcept {
    fn = reinterpret_cast<Fn>(library_symbol(lib, symbol));
    return fn != nullptr;
}

}  // namespace

NvmlOps NvmlClient::load_system_ops() noexcept {
    NvmlOps ops{};
    void* lib = load_nvml_library();
    if (!lib) return ops;
    if (!load_sym(lib, ops.init, "nvmlInit_v2")) {
        (void)load_sym(lib, ops.init, "nvmlInit");
    }
    if (!ops.init) return NvmlOps{};
    if (!load_sym(lib, ops.device_count, "nvmlDeviceGetCount_v2")) {
        (void)load_sym(lib, ops.device_count, "nvmlDeviceGetCount");
    }
    if (!load_sym(lib, ops.device_by_index, "nvmlDeviceGetHandleByIndex_v2")) {
        (void)load_sym(lib, ops.device_by_index, "nvmlDeviceGetHandleByIndex");
    }
    (void)load_sym(lib, ops.device_by_uuid, "nvmlDeviceGetHandleByUUID");
    if (!load_sym(lib, ops.device_by_pci, "nvmlDeviceGetHandleByPciBusId_v2")) {
        (void)load_sym(lib, ops.device_by_pci, "nvmlDeviceGetHandleByPciBusId");
    }
    (void)load_sym(lib, ops.memory_info, "nvmlDeviceGetMemoryInfo");
    (void)load_sym(lib, ops.compute_running_processes, "nvmlDeviceGetComputeRunningProcesses_v3");
    (void)load_sym(lib, ops.utilization_rates, "nvmlDeviceGetUtilizationRates");
    (void)load_sym(lib, ops.power_usage, "nvmlDeviceGetPowerUsage");
    if (!load_sym(lib, ops.power_limit, "nvmlDeviceGetEnforcedPowerLimit")) {
        (void)load_sym(lib, ops.power_limit, "nvmlDeviceGetPowerManagementLimit");
    }
    (void)load_sym(lib, ops.temperature, "nvmlDeviceGetTemperature");
    (void)load_sym(lib, ops.total_ecc_errors, "nvmlDeviceGetTotalEccErrors");
    (void)load_sym(lib, ops.clocks_throttle_reasons, "nvmlDeviceGetCurrentClocksThrottleReasons");
    return ops;
}

NvmlClient::NvmlClient(NvmlOps ops, bool notify_telemetry) noexcept
    : ops_(ops), notify_telemetry_(notify_telemetry) {
    if (!ops_.init) return;
    bool seh_fault = false;
    const NvmlReturn rc = invoke_nvml_seh(ops_.init, &seh_fault);
    if (seh_fault || is_nvml_tdr_fault(rc)) {
        trip_fault_latch(rc, seh_fault);
        return;
    }
    init_ok_ = (rc == k_nvml_success);
}

void NvmlClient::trip_fault_latch(NvmlReturn status, bool seh_fault) const noexcept {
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
NvmlReturn NvmlClient::guard_call(Fn fn, Args... args) const noexcept {
    if (faulted_.load(std::memory_order_acquire)) return k_nvml_err_gpu_is_lost;
    if (!init_ok_ || fn == nullptr) return k_nvml_err_not_supported;
    bool seh_fault = false;
    const NvmlReturn rc = invoke_nvml_seh(fn, &seh_fault, args...);
    if (seh_fault || is_nvml_tdr_fault(rc)) {
        trip_fault_latch(rc, seh_fault);
        return k_nvml_err_gpu_is_lost;
    }
    return rc;
}

NvmlReturn NvmlClient::device_count(unsigned int* out) const noexcept {
    return guard_call(ops_.device_count, out);
}

NvmlReturn NvmlClient::device_by_index(unsigned int index, NvmlDevice* out) const noexcept {
    return guard_call(ops_.device_by_index, index, out);
}

NvmlReturn NvmlClient::device_by_uuid(const char* uuid, NvmlDevice* out) const noexcept {
    return guard_call(ops_.device_by_uuid, uuid, out);
}

NvmlReturn NvmlClient::device_by_pci(const char* pci_bus_id, NvmlDevice* out) const noexcept {
    return guard_call(ops_.device_by_pci, pci_bus_id, out);
}

NvmlReturn NvmlClient::memory_info(NvmlDevice dev, NvmlMemory* out) const noexcept {
    return guard_call(ops_.memory_info, dev, out);
}

NvmlReturn NvmlClient::compute_running_processes(NvmlDevice dev, unsigned int* count,
                                                 NvmlProcessInfo* out) const noexcept {
    return guard_call(ops_.compute_running_processes, dev, count, out);
}

NvmlReturn NvmlClient::utilization_rates(NvmlDevice dev, NvmlUtilization* out) const noexcept {
    return guard_call(ops_.utilization_rates, dev, out);
}

NvmlReturn NvmlClient::power_usage(NvmlDevice dev, unsigned int* mw_out) const noexcept {
    return guard_call(ops_.power_usage, dev, mw_out);
}

NvmlReturn NvmlClient::power_limit(NvmlDevice dev, unsigned int* mw_out) const noexcept {
    return guard_call(ops_.power_limit, dev, mw_out);
}

NvmlReturn NvmlClient::temperature(NvmlDevice dev, unsigned int sensor,
                                   unsigned int* temp_c_out) const noexcept {
    return guard_call(ops_.temperature, dev, sensor, temp_c_out);
}

NvmlReturn NvmlClient::total_ecc_errors(NvmlDevice dev, unsigned int error_type,
                                        unsigned int counter_type,
                                        unsigned long long* count_out) const noexcept {
    return guard_call(ops_.total_ecc_errors, dev, error_type, counter_type, count_out);
}

NvmlReturn NvmlClient::clocks_throttle_reasons(NvmlDevice dev,
                                               unsigned long long* mask_out) const noexcept {
    return guard_call(ops_.clocks_throttle_reasons, dev, mask_out);
}

const NvmlClient& nvml_client() noexcept {
    static const NvmlClient client(NvmlClient::load_system_ops(), true);
    return client;
}

}  // namespace seppia::os

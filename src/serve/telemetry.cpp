#include "serve/telemetry.h"

#include "core/host/os.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

namespace seppia::serve::telemetry {
namespace {

std::optional<double> sample_cpu_pct() noexcept {
    static std::mutex mu;
    static os::CpuTicks prev{};
    static double last_pct = 0.0;
    const os::CpuTicks cur = os::cpu_ticks();
    if (!cur.valid) return std::nullopt;
    std::lock_guard lk(mu);
    if (!prev.valid) {
        prev = cur;
        return std::nullopt;
    }
    if (cur.total > prev.total && cur.idle >= prev.idle) {
        const uint64_t dt = cur.total - prev.total;
        const uint64_t di = cur.idle - prev.idle;
        const uint64_t busy = dt > di ? dt - di : 0;
        last_pct = std::clamp(100.0 * static_cast<double>(busy) / static_cast<double>(dt), 0.0, 100.0);
        prev = cur;
    }
    return last_pct;
}

struct NvmlUtilization {
    unsigned int gpu = 0;
    unsigned int memory = 0;
};

struct NvmlApi {
    void* device = nullptr;
    int (*get_util)(void*, NvmlUtilization*) = nullptr;
    int (*get_power)(void*, unsigned int*) = nullptr;
    int (*get_power_limit)(void*, unsigned int*) = nullptr;
    int (*get_temp)(void*, unsigned int, unsigned int*) = nullptr;
    bool ready = false;
};

const NvmlApi& nvml_api() noexcept {
    static const NvmlApi api = [] {
        NvmlApi out{};
        void* lib = os::open_library({"libnvidia-ml.so.1", "libnvidia-ml.so", "nvml.dll"});
        if (!lib) return out;
        auto load = [&](auto& fn, const char* sym) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(os::library_symbol(lib, sym));
            return fn != nullptr;
        };
        int (*init)() = nullptr;
        if (!load(init, "nvmlInit_v2") && !load(init, "nvmlInit")) return out;
        if (init() != 0) return out;

        int (*by_index)(unsigned int, void**) = nullptr;
        int (*by_uuid)(const char*, void**) = nullptr;
        if (!load(by_index, "nvmlDeviceGetHandleByIndex_v2") &&
            !load(by_index, "nvmlDeviceGetHandleByIndex")) {
            return out;
        }
        (void)load(by_uuid, "nvmlDeviceGetHandleByUUID");

        const std::string visible = seppia::env::str("CUDA_VISIBLE_DEVICES");
        const std::string_view first =
            visible.empty() ? std::string_view{} : std::string_view(visible).substr(0, visible.find(','));
        bool bound = false;
        if (!first.empty() && by_uuid && (first.starts_with("GPU-") || first.starts_with("MIG-"))) {
            const std::string uuid(first);
            bound = by_uuid(uuid.c_str(), &out.device) == 0 && out.device != nullptr;
        } else if (!first.empty()) {
            unsigned int idx = 0;
            const auto res = std::from_chars(first.data(), first.data() + first.size(), idx);
            if (res.ec == std::errc{} && res.ptr == first.data() + first.size()) {
                bound = by_index(idx, &out.device) == 0 && out.device != nullptr;
            }
        }
        if (!bound) {
            bound = by_index(0, &out.device) == 0 && out.device != nullptr;
        }
        if (!bound) return out;

        (void)load(out.get_util, "nvmlDeviceGetUtilizationRates");
        (void)load(out.get_power, "nvmlDeviceGetPowerUsage");
        if (!load(out.get_power_limit, "nvmlDeviceGetEnforcedPowerLimit")) {
            (void)load(out.get_power_limit, "nvmlDeviceGetPowerManagementLimit");
        }
        (void)load(out.get_temp, "nvmlDeviceGetTemperature");
        out.ready = true;
        return out;
    }();
    return api;
}

GpuMetrics sample_gpu() noexcept {
    GpuMetrics out{};
    const NvmlApi& nvml = nvml_api();
    if (!nvml.ready || !nvml.device) return out;
    if (nvml.get_util) {
        NvmlUtilization u{};
        if (nvml.get_util(nvml.device, &u) == 0) out.util_pct = static_cast<int>(std::min(u.gpu, 100U));
    }
    if (nvml.get_power) {
        unsigned int mw = 0;
        if (nvml.get_power(nvml.device, &mw) == 0) out.power_w = static_cast<double>(mw) / 1000.0;
    }
    if (nvml.get_power_limit) {
        unsigned int mw = 0;
        if (nvml.get_power_limit(nvml.device, &mw) == 0) out.power_limit_w = static_cast<double>(mw) / 1000.0;
    }
    if (nvml.get_temp) {
        unsigned int temp = 0;
        if (nvml.get_temp(nvml.device, 0, &temp) == 0) out.temp_c = static_cast<int>(temp);
    }
    return out;
}

SystemMetrics sample_system() {
    static const std::string cpu = os::cpu_name();
    SystemMetrics out{};
    out.cpu_name = cpu;
    out.cpu_pct = sample_cpu_pct();
    out.ram_total_bytes = os::ram_total_bytes();
    const std::size_t avail = os::ram_available_bytes();
    out.ram_used_bytes = out.ram_total_bytes > avail ? out.ram_total_bytes - avail : 0;
    const os::SwapInfo swap = os::swap_info();
    out.swap_total_bytes = swap.total_bytes;
    out.swap_used_bytes = swap.used_bytes;
    return out;
}

}  // namespace

Snapshot sample() {
    return Snapshot{sample_gpu(), sample_system()};
}

}  // namespace seppia::serve::telemetry

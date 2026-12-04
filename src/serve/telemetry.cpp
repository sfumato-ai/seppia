#include "serve/telemetry.h"

#include "core/host/os.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
#include <intrin.h>
#endif
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace seppia::serve::telemetry {
namespace {

std::string trim_copy(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

#if defined(__linux__)

std::string read_cpu_name() {
    std::ifstream in("/proc/cpuinfo");
    if (!in) return {};
    std::string line;
    std::string fallback;
    while (std::getline(in, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = trim_copy(std::string_view(line).substr(0, colon));
        if (key == "model name") return trim_copy(std::string_view(line).substr(colon + 1));
        if (fallback.empty() && (key == "Hardware" || key == "cpu model" || key == "Model Name")) {
            fallback = trim_copy(std::string_view(line).substr(colon + 1));
        }
    }
    return fallback;
}

bool parse_meminfo_kb(std::string_view line, const char* prefix, uint64_t& out_bytes) noexcept {
    if (!line.starts_with(prefix)) return false;
    std::string_view rest = line.substr(std::char_traits<char>::length(prefix));
    while (!rest.empty() && std::isspace(static_cast<unsigned char>(rest.front()))) rest.remove_prefix(1);
    uint64_t kb = 0;
    const auto res = std::from_chars(rest.data(), rest.data() + rest.size(), kb);
    if (res.ec != std::errc{}) return false;
    out_bytes = kb * 1024ULL;
    return true;
}

void read_linux_memory(SystemMetrics& out) noexcept {
    std::ifstream in("/proc/meminfo");
    if (!in) return;
    uint64_t mem_total = 0;
    uint64_t mem_avail = 0;
    uint64_t mem_free = 0;
    uint64_t swap_total = 0;
    uint64_t swap_free = 0;
    bool has_avail = false;
    std::string line;
    while (std::getline(in, line)) {
        if (parse_meminfo_kb(line, "MemTotal:", mem_total)) continue;
        if (parse_meminfo_kb(line, "MemAvailable:", mem_avail)) {
            has_avail = true;
            continue;
        }
        if (parse_meminfo_kb(line, "MemFree:", mem_free)) continue;
        if (parse_meminfo_kb(line, "SwapTotal:", swap_total)) continue;
        (void)parse_meminfo_kb(line, "SwapFree:", swap_free);
    }
    const uint64_t avail = has_avail ? mem_avail : mem_free;
    out.ram_total_bytes = mem_total;
    out.ram_used_bytes = mem_total > avail ? mem_total - avail : 0;
    out.swap_total_bytes = swap_total;
    out.swap_used_bytes = swap_total > swap_free ? swap_total - swap_free : 0;
}

struct CpuTicks {
    uint64_t total = 0;
    uint64_t idle = 0;
    bool valid = false;
};

CpuTicks read_linux_cpu_ticks() noexcept {
    std::ifstream in("/proc/stat");
    if (!in) return {};
    std::string line;
    if (!std::getline(in, line)) return {};
    std::istringstream iss(line);
    std::string tag;
    iss >> tag;
    if (tag != "cpu") return {};
    uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
    if (!(iss >> user >> nice >> sys >> idle)) return {};
    iss >> iowait >> irq >> softirq >> steal;
    const uint64_t idle_all = idle + iowait;
    const uint64_t total = user + nice + sys + idle_all + irq + softirq + steal;
    return CpuTicks{total, idle_all, total > 0};
}

std::optional<double> sample_cpu_pct() noexcept {
    static std::mutex mu;
    static CpuTicks prev = read_linux_cpu_ticks();
    static double last_pct = 0.0;
    const CpuTicks cur = read_linux_cpu_ticks();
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

#elif defined(_WIN32)

std::string read_cpu_name() {
#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
    int info[4]{};
    __cpuid(info, static_cast<int>(0x80000000U));
    if (static_cast<unsigned int>(info[0]) >= 0x80000004U) {
        std::array<char, 49> brand{};
        for (int i = 0; i < 3; ++i) {
            int regs[4]{};
            __cpuid(regs, static_cast<int>(0x80000002U + static_cast<unsigned int>(i)));
            std::memcpy(brand.data() + static_cast<std::size_t>(i) * 16, regs, 16);
        }
        return trim_copy(brand.data());
    }
#endif
    return trim_copy(seppia::env::str("PROCESSOR_IDENTIFIER"));
}

uint64_t filetime_u64(const FILETIME& ft) noexcept {
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | static_cast<uint64_t>(ft.dwLowDateTime);
}

std::optional<double> sample_cpu_pct() noexcept {
    static std::mutex mu;
    static uint64_t prev_total = 0;
    static uint64_t prev_idle = 0;
    static bool has_prev = false;
    static double last_pct = 0.0;
    FILETIME ft_idle{}, ft_kernel{}, ft_user{};
    if (!GetSystemTimes(&ft_idle, &ft_kernel, &ft_user)) return std::nullopt;
    const uint64_t idle = filetime_u64(ft_idle);
    const uint64_t total = filetime_u64(ft_kernel) + filetime_u64(ft_user);
    std::lock_guard lk(mu);
    if (!has_prev) {
        prev_total = total;
        prev_idle = idle;
        has_prev = true;
        return std::nullopt;
    }
    if (total > prev_total && idle >= prev_idle) {
        const uint64_t dt = total - prev_total;
        const uint64_t di = idle - prev_idle;
        const uint64_t busy = dt > di ? dt - di : 0;
        last_pct = std::clamp(100.0 * static_cast<double>(busy) / static_cast<double>(dt), 0.0, 100.0);
        prev_total = total;
        prev_idle = idle;
    }
    return last_pct;
}

void read_win_memory(SystemMetrics& out) noexcept {
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) return;
    out.ram_total_bytes = static_cast<uint64_t>(st.ullTotalPhys);
    out.ram_used_bytes =
        st.ullTotalPhys > st.ullAvailPhys ? static_cast<uint64_t>(st.ullTotalPhys - st.ullAvailPhys) : 0;
}

#else

std::string read_cpu_name() {
#if defined(__APPLE__)
    char buf[256]{};
    std::size_t len = sizeof(buf);
    if (::sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && len > 0) {
        return trim_copy(std::string_view(buf, strnlen(buf, sizeof(buf))));
    }
#endif
    return {};
}

std::optional<double> sample_cpu_pct() noexcept { return std::nullopt; }

#endif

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
    static const std::string cpu_name = read_cpu_name();
    SystemMetrics out{};
    out.cpu_name = cpu_name;
    out.cpu_pct = sample_cpu_pct();
#if defined(__linux__)
    read_linux_memory(out);
#elif defined(_WIN32)
    read_win_memory(out);
#else
    out.ram_total_bytes = os::ram_total_bytes();
    const std::size_t avail = os::ram_available_bytes();
    out.ram_used_bytes = out.ram_total_bytes > avail ? out.ram_total_bytes - avail : 0;
#endif
    return out;
}

}  // namespace

Snapshot sample() {
    return Snapshot{sample_gpu(), sample_system()};
}

}  // namespace seppia::serve::telemetry

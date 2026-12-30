#include "serve/telemetry.h"

#include "core/log.h"
#include "core/os.h"
#include "cuda/nvml.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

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

struct TelemetryDevices {
    std::array<cuda::nvml::Handle, k_max_gpus> devices{};
    int device_count = 0;
    mutable std::array<std::atomic<bool>, k_max_gpus> ecc_unsupported{};
    mutable std::array<std::atomic<bool>, k_max_gpus> throttle_unsupported{};
    bool has_source = false;
};

struct PciBusMap {
    std::mutex mu;
    std::array<std::string, k_max_gpus> ids{};
    std::array<cuda::nvml::Handle, k_max_gpus> handles{};
    std::array<bool, k_max_gpus> resolved{};
    int count = 0;
};

PciBusMap& pci_bus_map() {
    static PciBusMap map;
    return map;
}

std::atomic<ProcessVramReader>& process_vram_reader_slot() noexcept {
    static std::atomic<ProcessVramReader> reader{nullptr};
    return reader;
}

void warn_nvml_unavailable() noexcept {
    static std::once_flag once;
    std::call_once(once, [] {
        try {
            log::warn("telemetry: NVML unavailable; GPU telemetry metrics disabled");
        } catch (...) {
        }
    });
}

const TelemetryDevices& telemetry_devices() noexcept {
    static const std::unique_ptr<TelemetryDevices> state = [] {
        auto ptr = std::make_unique<TelemetryDevices>();
        TelemetryDevices& out = *ptr;
        const cuda::nvml::Client& nvml = cuda::nvml::client();
        if (!nvml.is_ready() || !nvml.has_device_by_index()) {
            warn_nvml_unavailable();
            return ptr;
        }

        const std::string visible = os::cuda_visible_devices();
        const std::vector<VisibleDevice> parsed = parse_visible_devices(visible);
        if (!parsed.empty()) {
            for (const VisibleDevice& dev : parsed) {
                if (out.device_count >= k_max_gpus || !nvml.is_ready()) break;
                cuda::nvml::Handle handle = nullptr;
                bool ok = false;
                if (dev.is_uuid && nvml.has_device_by_uuid()) {
                    ok = nvml.device_by_uuid(dev.uuid.c_str(), &handle) == cuda::nvml::k_success &&
                         handle != nullptr;
                } else if (!dev.is_uuid) {
                    ok = nvml.device_by_index(dev.index, &handle) == cuda::nvml::k_success &&
                         handle != nullptr;
                }
                if (ok) {
                    out.devices[static_cast<std::size_t>(out.device_count++)] = handle;
                }
            }
        } else if (visible.empty()) {
            unsigned int count = 0;
            if (nvml.has_device_count() && nvml.device_count(&count) == cuda::nvml::k_success) {
                const unsigned int capped =
                    std::min<unsigned int>(count, static_cast<unsigned int>(k_max_gpus));
                for (unsigned int i = 0; i < capped && nvml.is_ready(); ++i) {
                    cuda::nvml::Handle handle = nullptr;
                    if (nvml.device_by_index(i, &handle) == cuda::nvml::k_success && handle != nullptr) {
                        out.devices[static_cast<std::size_t>(out.device_count++)] = handle;
                    }
                }
            } else if (nvml.is_ready()) {
                cuda::nvml::Handle handle = nullptr;
                if (nvml.device_by_index(0, &handle) == cuda::nvml::k_success && handle != nullptr) {
                    out.devices[0] = handle;
                    out.device_count = 1;
                }
            }
        }

        out.has_source = (out.device_count > 0 || nvml.has_device_by_pci());
        return ptr;
    }();
    return *state;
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

cuda::nvml::Handle resolve_nvml_device(const cuda::nvml::Client& nvml, const TelemetryDevices& devs,
                                   int device_index) noexcept {
    if (device_index < 0 || device_index >= k_max_gpus || !nvml.is_ready()) return nullptr;
    const auto idx = static_cast<std::size_t>(device_index);
    if (nvml.has_device_by_pci()) {
        auto& map = pci_bus_map();
        std::lock_guard<std::mutex> lk(map.mu);
        if (device_index < map.count && !map.ids[idx].empty()) {
            if (!map.resolved[idx]) {
                cuda::nvml::Handle handle = nullptr;
                const cuda::nvml::Status rc = nvml.device_by_pci(map.ids[idx].c_str(), &handle);
                if (!nvml.is_ready()) return nullptr;
                map.handles[idx] = (rc == cuda::nvml::k_success) ? handle : nullptr;
                map.resolved[idx] = true;
            }
            if (map.handles[idx] != nullptr) return map.handles[idx];
        }
    }
    return device_index < devs.device_count ? devs.devices[idx] : nullptr;
}

}  // namespace

void set_device_pci_bus_ids(std::span<const std::string> pci_bus_ids) {
    auto& map = pci_bus_map();
    std::lock_guard<std::mutex> lk(map.mu);
    const int n = std::min<int>(static_cast<int>(pci_bus_ids.size()), k_max_gpus);
    map.count = n;
    for (int i = 0; i < k_max_gpus; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        map.ids[idx] = i < n ? std::string(parse::trim_ascii(pci_bus_ids[idx])) : std::string{};
        map.handles[idx] = nullptr;
        map.resolved[idx] = false;
    }
}

std::optional<std::string> device_pci_bus_id(int device_index) {  // dead-wiring-ok: test-hook
    if (device_index < 0 || device_index >= k_max_gpus) return std::nullopt;
    auto& map = pci_bus_map();
    std::lock_guard<std::mutex> lk(map.mu);
    const auto idx = static_cast<std::size_t>(device_index);
    if (device_index >= map.count || map.ids[idx].empty()) return std::nullopt;
    return map.ids[idx];
}

void set_process_vram_reader(ProcessVramReader reader) noexcept {
    process_vram_reader_slot().store(reader, std::memory_order_release);
}

void decode_throttle_mask(uint64_t mask, GpuMetrics& out) noexcept {
    out.throttle_reasons_mask = mask;
    out.throttle_power = (mask & 0x04ULL) != 0;
    out.throttle_hw_slowdown = (mask & 0x08ULL) != 0;
    out.throttle_sw_thermal = (mask & 0x20ULL) != 0;
    out.throttle_thermal = (mask & 0x40ULL) != 0;
}

std::vector<VisibleDevice> parse_visible_devices(std::string_view env_value) {
    std::vector<VisibleDevice> out;
    const std::string_view trimmed = parse::trim_ascii(env_value);
    if (trimmed.empty()) return out;
    std::size_t pos = 0;
    while (pos <= trimmed.size() && static_cast<int>(out.size()) < k_max_gpus) {
        const std::size_t comma = trimmed.find(',', pos);
        const std::string_view tok = parse::trim_ascii(
            comma == std::string_view::npos ? trimmed.substr(pos) : trimmed.substr(pos, comma - pos));
        if (!tok.empty()) {
            if (tok.starts_with("GPU-") || tok.starts_with("MIG-")) {
                out.push_back(VisibleDevice{true, 0, std::string(tok)});
            } else {
                int parsed_idx = -1;
                const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), parsed_idx);
                if (ec == std::errc{} && ptr == tok.data() + tok.size() && parsed_idx >= 0) {
                    out.push_back(VisibleDevice{false, static_cast<unsigned int>(parsed_idx), {}});
                }
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

GpuMetrics sample_gpu(int device_index) noexcept {
    GpuMetrics out{};
    if (device_index < 0 || device_index >= k_max_gpus) return out;
    if (const ProcessVramReader reader =
            process_vram_reader_slot().load(std::memory_order_acquire)) {
        out.process_vram_bytes = reader(device_index);
    }
    const cuda::nvml::Client& nvml = cuda::nvml::client();
    const TelemetryDevices& devs = telemetry_devices();
    if (!nvml.is_ready() || !devs.has_source) return out;
    const auto idx = static_cast<std::size_t>(device_index);
    cuda::nvml::Handle dev = resolve_nvml_device(nvml, devs, device_index);
    if (!dev || !nvml.is_ready()) return out;

    if (nvml.has_utilization_rates()) {
        cuda::nvml::Utilization u{};
        if (nvml.utilization_rates(dev, &u) == cuda::nvml::k_success) {
            out.util_pct = static_cast<int>(std::min(u.gpu, 100U));
            out.mem_util_pct = static_cast<int>(std::min(u.memory, 100U));
        } else if (!nvml.is_ready()) {
            return {};
        }
    }
    if (nvml.has_power_usage()) {
        unsigned int mw = 0;
        if (nvml.power_usage(dev, &mw) == cuda::nvml::k_success) {
            out.power_w = static_cast<double>(mw) / 1000.0;
        } else if (!nvml.is_ready()) {
            return {};
        }
    }
    if (nvml.has_power_limit()) {
        unsigned int mw = 0;
        if (nvml.power_limit(dev, &mw) == cuda::nvml::k_success) {
            out.power_limit_w = static_cast<double>(mw) / 1000.0;
        } else if (!nvml.is_ready()) {
            return {};
        }
    }
    if (nvml.has_temperature()) {
        unsigned int temp = 0;
        if (nvml.temperature(dev, cuda::nvml::k_temperature_gpu, &temp) == cuda::nvml::k_success) {
            out.temp_c = static_cast<int>(temp);
        } else if (!nvml.is_ready()) {
            return {};
        }
    }
    if (nvml.has_memory_info()) {
        cuda::nvml::Memory mem{};
        if (nvml.memory_info(dev, &mem) == cuda::nvml::k_success) {
            out.vram_used_bytes = static_cast<uint64_t>(mem.used);
            out.vram_total_bytes = static_cast<uint64_t>(mem.total);
        } else if (!nvml.is_ready()) {
            return {};
        }
    }
    if (!out.process_vram_bytes.has_value() &&
        (nvml.has_compute_running_processes() || nvml.has_graphics_running_processes())) {
        if (const auto proc = nvml.process_usage_bytes(dev, os::process_id(), 0)) {
            out.process_vram_bytes = static_cast<uint64_t>(*proc);
        } else if (!nvml.is_ready()) {
            return {};
        }
    }
    if (nvml.has_total_ecc_errors() && !devs.ecc_unsupported[idx].load(std::memory_order_acquire)) {
        unsigned long long corr = 0;
        unsigned long long uncorr = 0;
        const cuda::nvml::Status rc_c =
            nvml.total_ecc_errors(dev, cuda::nvml::k_ecc_corrected, cuda::nvml::k_volatile_ecc, &corr);
        if (!nvml.is_ready()) return {};
        const cuda::nvml::Status rc_u = nvml.total_ecc_errors(
            dev, cuda::nvml::k_ecc_uncorrected, cuda::nvml::k_volatile_ecc, &uncorr);
        if (!nvml.is_ready()) return {};
        if (rc_c == cuda::nvml::k_err_not_supported && rc_u == cuda::nvml::k_err_not_supported) {
            devs.ecc_unsupported[idx].store(true, std::memory_order_release);
        } else {
            if (rc_c == cuda::nvml::k_success) out.ecc_corrected = static_cast<uint64_t>(corr);
            if (rc_u == cuda::nvml::k_success) out.ecc_uncorrected = static_cast<uint64_t>(uncorr);
        }
    }
    if (nvml.has_clocks_throttle_reasons() &&
        !devs.throttle_unsupported[idx].load(std::memory_order_acquire)) {
        unsigned long long mask = 0;
        const cuda::nvml::Status rc = nvml.clocks_throttle_reasons(dev, &mask);
        if (!nvml.is_ready()) return {};
        if (rc == cuda::nvml::k_success) {
            decode_throttle_mask(static_cast<uint64_t>(mask), out);
        } else if (rc == cuda::nvml::k_err_not_supported) {
            devs.throttle_unsupported[idx].store(true, std::memory_order_release);
        }
    }
    return out;
}

Snapshot sample(int device_index) {
    return Snapshot{sample_gpu(device_index), sample_system()};
}

}  // namespace seppia::serve::telemetry

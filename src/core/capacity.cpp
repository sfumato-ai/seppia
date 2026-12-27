#include "core/capacity.h"

#include "core/capacity_host.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/os.h"
#include "core/os/nvml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace seppia::cuda {
namespace {

using admission::Account;
using admission::Limit;
using admission::Reading;
using admission::Resource;
using admission::ResourceKind;

void format_device_uuid(const cudaUUID_t& uuid, char (&out)[64]) noexcept {
    const auto* b = reinterpret_cast<const unsigned char*>(uuid.bytes);
    std::snprintf(out, sizeof(out),
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                  b[13], b[14], b[15]);
}

os::NvmlDevice lookup_nvml_device(const os::NvmlClient& nvml, int device) {
    if (!nvml.is_ready() || device < 0) return nullptr;
    char pci[64]{};
    const bool has_pci =
        cudaDeviceGetPCIBusId(pci, static_cast<int>(sizeof(pci)), device) == cudaSuccess;
    if (!has_pci) (void)cudaGetLastError();

    char uuid[64]{};
    bool has_uuid = false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        format_device_uuid(prop.uuid, uuid);
        has_uuid = true;
    } else {
        (void)cudaGetLastError();
    }
    bool allow_index_fallback = !os::has_env("CUDA_VISIBLE_DEVICES");
    if (allow_index_fallback && nvml.has_device_count()) {
        unsigned int count = 0;
        const os::NvmlReturn crc = nvml.device_count(&count);
        const bool pci_order = env::str("CUDA_DEVICE_ORDER") == "PCI_BUS_ID";
        allow_index_fallback =
            nvml_available_status(crc) &&
            os::nvml_index_fallback_safe(false, pci_order, count,
                                         static_cast<unsigned int>(device));
    }
    return nvml.lookup_device(has_pci ? pci : nullptr, has_uuid ? uuid : nullptr,
                              static_cast<unsigned int>(device), allow_index_fallback);
}

std::size_t query_graph_pool_reserved_bytes(int device) noexcept {
    std::size_t bytes = 0;
    if (cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrReservedMemCurrent, &bytes) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return bytes;
}

std::size_t query_default_mempool_reserved_bytes(int device) noexcept {
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess || pool == nullptr) {
        (void)cudaGetLastError();
        return 0;
    }
    std::size_t bytes = 0;
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return bytes;
}

DeviceVramInfo query_vram_locked(int device) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        throw std::invalid_argument("invalid CUDA device ordinal " + std::to_string(device));
    }
    DeviceGuard guard(device);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (total_bytes == 0 || free_bytes > total_bytes) {
        throw std::runtime_error("invalid CUDA memory reading");
    }
    return {free_bytes, total_bytes};
}

std::size_t free_device_bytes(int device) {
    const auto info = query_vram_locked(device);
    return std::min(info.free_bytes, nvml_free_bytes(device).value_or(info.free_bytes));
}

std::size_t record_or_get_external_baseline(int device, std::size_t initial_external_bytes,
                                            bool record) noexcept {
    static std::mutex mu;
    static std::unordered_map<int, std::size_t> baselines;
    std::lock_guard lock(mu);
    const auto it = baselines.find(device);
    if (it != baselines.end()) return it->second;
    if (record) {
        baselines.emplace(device, initial_external_bytes);
        return initial_external_bytes;
    }
    return 0;
}

std::optional<std::size_t> process_usage_bytes_for(int device, std::size_t min_owned_bytes) {
    const os::NvmlClient& nvml = os::nvml_client();
    if (!nvml.has_compute_running_processes() && !nvml.has_graphics_running_processes()) {
        return {};
    }
    const os::NvmlDevice handle = lookup_nvml_device(nvml, device);
    if (!handle) return {};
    return nvml.process_usage_bytes(handle, os::process_id(), min_owned_bytes);
}

Reading sample_device(int device, std::size_t owned_bytes, bool is_unified_memory) {
    const auto info = query_vram_locked(device);
    const auto nvml_free = nvml_free_bytes(device);
    const std::size_t reported_free =
        nvml_free ? std::min(info.free_bytes, *nvml_free) : info.free_bytes;
    const auto nvml_proc = process_usage_bytes_for(device, owned_bytes);
    const std::size_t device_used =
        info.total_bytes > reported_free ? (info.total_bytes - reported_free) : std::size_t{0};
    const std::size_t baseline =
        record_or_get_external_baseline(device, device_used, owned_bytes == 0);
    const std::size_t host_total = is_unified_memory ? os::ram_total_bytes() : 0;
    return observe_device_reading(DeviceObservationInput{
        .reported_free_bytes = reported_free,
        .total_bytes = info.total_bytes,
        .owned_bytes = owned_bytes,
        .nvml_process_usage_bytes = nvml_proc,
        .external_baseline_used_bytes = baseline,
        .graph_pool_reserved_bytes = query_graph_pool_reserved_bytes(device),
        .default_mempool_reserved_bytes = query_default_mempool_reserved_bytes(device),
        .is_unified_memory = is_unified_memory,
        .host_total_ram_bytes = host_total,
    });
}

Limit discover_device(Resource resource) {
    if (resource.kind != ResourceKind::device) throw std::invalid_argument("missing resource");
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, resource.id));
    const bool is_uma = integrated != 0;
    const auto reading = sample_device(resource.id, 0, is_uma);
    return {resource,
            Account{.free_bytes = reading.free_bytes,
                    .cap_bytes = reading.cap_bytes,
                    .observed_used_bytes = reading.used_bytes},
            true,
            is_uma};
}

constexpr std::array k_host_scopes{Resource{ResourceKind::ram}, Resource{ResourceKind::commit},
                                    Resource{ResourceKind::pin}, Resource{ResourceKind::cgroup}};

std::optional<Reading> observe_host(const Limit& limit, const os::HostCapacity& host) {
    const auto& mem = host.memory;
    if (!mem.total_bytes || limit.resource.id != 0) return {};
    const auto kind = limit.resource.kind;
    const auto owned = limit.account.owned_bytes;
    const auto remaining = mem.total_bytes > owned ? mem.total_bytes - owned : 0;
    if (kind == ResourceKind::ram) {
        return Reading{.free_bytes = std::min(mem.available_bytes, remaining),
                       .cap_bytes = mem.total_bytes};
    }
    if (kind == ResourceKind::commit) return Reading{.free_bytes = mem.commit_available_bytes};
    if (kind == ResourceKind::cgroup) {
        if (host.cgroup_available_bytes) {
            return Reading{.free_bytes = *host.cgroup_available_bytes};
        }
        if (limit.is_resolved) {
            return Reading{.free_bytes = limit.account.free_bytes,
                           .cap_bytes = limit.account.cap_bytes,
                           .used_bytes = limit.account.observed_used_bytes};
        }
        return {};
    }
    if (kind == ResourceKind::pin) {
        const auto cap = host.pin_limit_bytes;
        return Reading{.free_bytes = cap > owned ? std::min(cap - owned, remaining) : 0,
                       .cap_bytes = cap};
    }
    return {};
}

}  // namespace

DeviceVramInfo device_vram_info(int device) {
    if (device == -1) CUDA_CHECK(cudaGetDevice(&device));
    return query_vram_locked(device);
}

std::optional<DeviceVramInfo> try_device_vram_info(int device) noexcept {
    try {
        return device_vram_info(device);
    } catch (...) {
        (void)cudaGetLastError();
        return {};
    }
}

std::optional<DeviceVramInfo> telemetry_vram_info(int device) noexcept {
    return try_device_vram_info(device);
}

std::size_t available_vram_above_floor(int device, std::size_t floor_bytes) {
    if (device == -1) CUDA_CHECK(cudaGetDevice(&device));
    const auto free_bytes = free_device_bytes(device);
    auto& ledger = memory_ledger();
    const Resource target{ResourceKind::device, device};
    if (const auto inspected = ledger.inspect(target)) {
        ledger.refresh(observe_memory, false, std::span(&target, 1));
        const auto current = ledger.inspect(target).value();
        const auto& account = current.account;
        const auto available = checked::add(account.free_bytes, account.returned_bytes);
        const auto effective_floor = std::max(account.floor_bytes, floor_bytes);
        const auto committed =
            checked::add(effective_floor, checked::add(account.charged_bytes, account.pending_bytes));
        const auto physical_headroom = available > committed ? available - committed : 0;
        if (!account.cap_bytes) return physical_headroom;
        const auto owned = checked::add(std::max(account.owned_bytes, account.observed_used_bytes),
                                        account.pending_owned_bytes);
        const auto cap_headroom = *account.cap_bytes > owned ? *account.cap_bytes - owned : 0;
        return std::min(physical_headroom, cap_headroom);
    }
    return free_bytes > floor_bytes ? free_bytes - floor_bytes : 0;
}

std::optional<std::size_t> try_available_vram_above_floor(int device,
                                                          std::size_t floor_bytes) noexcept {
    try {
        return available_vram_above_floor(device, floor_bytes);
    } catch (...) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
}

std::size_t available_ram_above_floor(std::size_t floor_bytes) noexcept {
    try {
        (void)refresh_host_memory();
        return admission::available_ram_above_floor(&memory_ledger(), os::host_mem_info(),
                                                    floor_bytes);
    } catch (...) {
        return admission::available_ram_above_floor(nullptr, os::host_mem_info(), floor_bytes);
    }
}

std::size_t graph_pool_reserved_bytes(int device) noexcept {
    if (device == -1) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
    }
    return query_graph_pool_reserved_bytes(device);
}

std::optional<std::size_t> nvml_free_bytes(int device) {
    const os::NvmlClient& nvml = os::nvml_client();
    if (!nvml.has_memory_info()) return {};
    const os::NvmlDevice handle = lookup_nvml_device(nvml, device);
    if (!handle) return {};
    os::NvmlMemory info{};
    const os::NvmlReturn rc = nvml.memory_info(handle, &info);
    if (!nvml_available_status(rc)) {
        nvml.note_unavailable(rc);
        return {};
    }
    if (!info.total || info.free > info.total) throw std::runtime_error("invalid NVML memory reading");
    return checked::narrow<std::size_t>(info.free);
}

std::optional<std::size_t> process_usage_bytes(int device) {
    return process_usage_bytes_for(device, 0);
}

std::optional<Reading> observe_memory(const Limit& limit) {
    const auto id = limit.resource;
    if (id.kind == ResourceKind::device) {
        return sample_device(id.id, limit.account.owned_bytes, limit.is_unified_memory);
    }
    return observe_host(limit, os::host_capacity());
}

admission::Ledger& memory_ledger() {
    static admission::Ledger ledger([] {
        const auto host = os::host_capacity();
        std::vector<Limit> limits;
        for (auto scope : k_host_scopes) {
            if (scope.kind == ResourceKind::cgroup && !host.cgroup_available_bytes) continue;
            Limit limit{scope, {}};
            const auto reading = observe_host(limit, host);
            limit.is_resolved = reading.has_value();
            if (reading) {
                limit.account.free_bytes = reading->free_bytes;
                limit.account.cap_bytes = reading->cap_bytes;
            }
            limits.push_back(limit);
        }
        return limits;
    }(), discover_device);
    return ledger;
}

std::size_t refresh_host_memory() {
    auto& ledger = memory_ledger();
    const bool has_cgroup = ledger.inspect({ResourceKind::cgroup}).has_value();
    const auto scopes = std::span(k_host_scopes).first(k_host_scopes.size() - !has_cgroup);
    std::optional<os::HostCapacity> host;
    ledger.refresh([&](const Limit& limit) {
        if (!host) host = os::host_capacity();
        return observe_host(limit, *host);
    }, false, scopes);
    return host->pin_headroom_bytes;
}

}  // namespace seppia::cuda

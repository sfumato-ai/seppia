#include "core/capacity.h"

#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/os.h"
#include "core/os/nvml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::cuda {
namespace {

using admission::Account;
using admission::Limit;
using admission::Reading;
using admission::Resource;
using admission::ResourceKind;

bool nvml_available(os::NvmlReturn status) {
    if (status == os::k_nvml_success) return true;
    if (status == os::k_nvml_err_not_supported || status == os::k_nvml_err_no_permission ||
        os::is_nvml_tdr_fault(status)) {
        return false;
    }
    throw std::runtime_error("NVML query failed with status " + std::to_string(int(status)));
}

os::NvmlDevice lookup_nvml_device(const os::NvmlClient& nvml, int device) {
    if (!nvml.has_device_by_pci()) return nullptr;
    char pci[64]{};
    CUDA_CHECK(cudaDeviceGetPCIBusId(pci, static_cast<int>(sizeof(pci)), device));
    os::NvmlDevice result = nullptr;
    if (!nvml_available(nvml.device_by_pci(pci, &result))) return nullptr;
    if (!result) throw std::runtime_error("NVML returned an empty device");
    return result;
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

Limit discover_device(Resource resource) {
    if (resource.kind != ResourceKind::device) throw std::invalid_argument("missing resource");
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, resource.id));
    return {resource, Account{.free_bytes = free_device_bytes(resource.id)}, true, integrated != 0};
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
    if (kind == ResourceKind::cgroup && host.cgroup_available_bytes) {
        return Reading{.free_bytes = *host.cgroup_available_bytes};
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

std::optional<std::size_t> nvml_free_bytes(int device) {
    const os::NvmlClient& nvml = os::nvml_client();
    if (!nvml.has_memory_info()) return {};
    const os::NvmlDevice handle = lookup_nvml_device(nvml, device);
    if (!handle) return {};
    os::NvmlMemory info{};
    if (!nvml_available(nvml.memory_info(handle, &info))) return {};
    if (!info.total || info.free > info.total) throw std::runtime_error("invalid NVML memory reading");
    return checked::narrow<std::size_t>(info.free);
}

std::optional<std::size_t> process_usage_bytes(int device) {
    const os::NvmlClient& nvml = os::nvml_client();
    if (!nvml.has_compute_running_processes()) return {};
    const os::NvmlDevice handle = lookup_nvml_device(nvml, device);
    if (!handle) return {};
    std::vector<os::NvmlProcessInfo> entries;
    for (;;) {
        unsigned count = checked::narrow<unsigned>(entries.size());
        const auto status =
            nvml.compute_running_processes(handle, &count, entries.empty() ? nullptr : entries.data());
        if (status == os::k_nvml_err_insufficient_size) {
            if (count <= entries.size()) throw std::runtime_error("invalid NVML process count");
            entries.resize(count);
            continue;
        }
        if (!nvml_available(status)) return {};
        if (count > entries.size()) throw std::runtime_error("incomplete NVML process list");
        entries.resize(count);
        break;
    }
    const auto process = std::ranges::find(entries, os::process_id(), &os::NvmlProcessInfo::pid);
    if (process == entries.end() ||
        process->used_gpu_memory == std::numeric_limits<unsigned long long>::max()) return {};
    return checked::narrow<std::size_t>(process->used_gpu_memory);
}

std::optional<Reading> observe_memory(const Limit& limit) {
    const auto id = limit.resource;
    const auto& account = limit.account;
    if (id.kind == ResourceKind::device) {
        return Reading{.free_bytes = free_device_bytes(id.id)};
    }
    if (id.kind == ResourceKind::process) {
        const auto usage = process_usage_bytes(id.id);
        if (!usage) return {};
        const auto avail =
            account.cap_bytes ? (*account.cap_bytes > *usage ? *account.cap_bytes - *usage : 0)
                              : account.free_bytes;
        return Reading{.free_bytes = avail, .used_bytes = *usage};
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

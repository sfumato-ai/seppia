#include "core/capacity.h"

#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/os.h"

#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace seppia::cuda {
namespace {

using admission::Account;
using admission::Limit;
using admission::Reading;
using admission::Resource;
using admission::ResourceKind;

bool available(nvmlReturn_t status) {
    if (status == NVML_SUCCESS) return true;
    if (status == NVML_ERROR_NOT_SUPPORTED || status == NVML_ERROR_NO_PERMISSION) return false;
    throw std::runtime_error("NVML query failed with status " + std::to_string(int(status)));
}

struct Nvml {
    decltype(&nvmlDeviceGetHandleByPciBusId_v2) handle = nullptr;
    decltype(&nvmlDeviceGetMemoryInfo) memory = nullptr;
    decltype(&nvmlDeviceGetComputeRunningProcesses_v3) processes = nullptr;

    Nvml() {
        void* lib = os::load_nvml_library();
        if (!lib) return;
        const auto load = [&](auto& fn, const char* symbol) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
                os::library_symbol(lib, symbol));
        };
        decltype(&nvmlInit_v2) init = nullptr;
        load(init, "nvmlInit_v2");
        if (!init || !available(init())) return;
        load(handle, "nvmlDeviceGetHandleByPciBusId_v2");
        load(memory, "nvmlDeviceGetMemoryInfo");
        load(processes, "nvmlDeviceGetComputeRunningProcesses_v3");
    }

    nvmlDevice_t lookup(int device) const {
        if (!handle) return nullptr;
        char pci[64]{};
        CUDA_CHECK(cudaDeviceGetPCIBusId(pci, static_cast<int>(sizeof(pci)), device));
        nvmlDevice_t result = nullptr;
        if (!available(handle(pci, &result))) return nullptr;
        if (!result) throw std::runtime_error("NVML returned an empty device");
        return result;
    }
};

const Nvml& nvml() {
    static const Nvml api;
    return api;
}

std::size_t free_device_bytes(int device) {
    DeviceGuard guard(device);
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (total == 0 || free > total) throw std::runtime_error("invalid CUDA memory reading");
    return std::min(free, nvml_free_bytes(device).value_or(free));
}

Limit discover_device(Resource resource) {
    if (resource.kind != ResourceKind::device) throw std::invalid_argument("missing resource");
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, resource.id));
    return {resource, Account{.free_bytes = free_device_bytes(resource.id)}, true, integrated != 0};
}

}  // namespace

std::optional<std::size_t> nvml_free_bytes(int device) {
    const auto& api = nvml();
    const auto handle = api.lookup(device);
    if (!handle || !api.memory) return {};
    nvmlMemory_t info{};
    if (!available(api.memory(handle, &info))) return {};
    if (!info.total || info.free > info.total) throw std::runtime_error("invalid NVML memory reading");
    return checked::narrow<std::size_t>(info.free);
}

std::optional<std::size_t> process_usage_bytes(int device) {
    const auto& api = nvml();
    const auto handle = api.lookup(device);
    if (!handle || !api.processes) return {};
    std::vector<nvmlProcessInfo_t> entries;
    for (;;) {
        unsigned count = checked::narrow<unsigned>(entries.size());
        const auto status = api.processes(handle, &count, entries.empty() ? nullptr : entries.data());
        if (status == NVML_ERROR_INSUFFICIENT_SIZE) {
            if (count <= entries.size()) throw std::runtime_error("invalid NVML process count");
            entries.resize(count);
            continue;
        }
        if (!available(status)) return {};
        if (count > entries.size()) throw std::runtime_error("incomplete NVML process list");
        entries.resize(count);
        break;
    }
    const auto process = std::ranges::find(entries, os::process_id(), &nvmlProcessInfo_t::pid);
    if (process == entries.end() ||
        process->usedGpuMemory == std::numeric_limits<unsigned long long>::max()) return {};
    return checked::narrow<std::size_t>(process->usedGpuMemory);
}

std::optional<Reading> observe_memory(const Limit& limit) {
    const auto id = limit.resource;
    const auto& account = limit.account;
    if (id.kind == ResourceKind::device) {
        return Reading{free_device_bytes(id.id), 0};
    }
    if (id.kind == ResourceKind::process) {
        const auto usage = process_usage_bytes(id.id);
        if (!usage) return {};
        return Reading{account.free_bytes, *usage};
    }
    if (id.kind == ResourceKind::pin) {
        const auto limit_bytes = os::host_pin_limit_bytes();
        return Reading{limit_bytes, account.owned_bytes};
    }
    const auto host = os::host_mem_info();
    if (!host.total_bytes) return {};
    if (id.kind == ResourceKind::ram) return Reading{host.available_bytes, account.floor_bytes};
    if (id.kind == ResourceKind::commit) return Reading{host.commit_available_bytes, account.floor_bytes};
    return {};
}

admission::Ledger& memory_ledger() {
    static admission::Ledger ledger([] {
        const auto host = os::host_mem_info();
        const auto pin = os::host_pin_limit_bytes();
        return std::vector<Limit>{
            {{ResourceKind::ram}, Account{.free_bytes = host.available_bytes}, host.total_bytes != 0},
            {{ResourceKind::commit}, Account{.free_bytes = host.commit_available_bytes}, host.total_bytes != 0},
            {{ResourceKind::pin}, Account{.free_bytes = pin, .cap_bytes = pin}},
        };
    }(), discover_device);
    return ledger;
}

}  // namespace seppia::cuda

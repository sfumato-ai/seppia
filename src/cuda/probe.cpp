#include "cuda/probe.h"

#include "core/checked.h"
#include "core/os.h"
#include "cuda/check.h"
#include "cuda/error.h"
#include "cuda/heap.h"
#include "cuda/nvml.h"
#include "seppia/mem.h"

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

namespace detail {

bool supports_default_mempool(int device) noexcept {
    if (device < 0 || is_wddm_device(device)) return false;
    int pools_supported = 0;
    if (cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, device) !=
        cudaSuccess) {
        clear_nonfatal_error();
        return false;
    }
    return pools_supported != 0;
}

}  // namespace detail

namespace {

using mem::Account;
using mem::Limit;
using mem::Reading;
using mem::Resource;
using mem::ResourceKind;

void format_device_uuid(const cudaUUID_t& uuid, char (&out)[64]) noexcept {
    const auto* b = reinterpret_cast<const unsigned char*>(uuid.bytes);
    std::snprintf(out, sizeof(out),
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                  b[13], b[14], b[15]);
}

nvml::Handle lookup_nvml_device(const nvml::Client& api, int device) {
    if (!api.is_ready() || device < 0) return nullptr;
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
    if (allow_index_fallback && api.has_device_count()) {
        unsigned int count = 0;
        const nvml::Status crc = api.device_count(&count);
        const bool pci_order = env::str("CUDA_DEVICE_ORDER") == "PCI_BUS_ID";
        allow_index_fallback =
            nvml_available_status(crc) &&
            nvml::index_fallback_safe(false, pci_order, count, static_cast<unsigned int>(device));
    }
    return api.lookup_device(has_pci ? pci : nullptr, has_uuid ? uuid : nullptr,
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
    if (!detail::supports_default_mempool(device)) return 0;
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess || pool == nullptr) {
        clear_nonfatal_error();
        return 0;
    }
    std::size_t bytes = 0;
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &bytes) != cudaSuccess) {
        clear_nonfatal_error();
        return 0;
    }
    return bytes;
}

struct NvmlMemReading {
    std::size_t free_bytes = 0;
    std::size_t used_bytes = 0;
    std::size_t total_bytes = 0;
};

std::optional<NvmlMemReading> query_nvml_memory(int device) {
    const nvml::Client& api = nvml::client();
    if (!api.has_memory_info()) return std::nullopt;
    const nvml::Handle handle = lookup_nvml_device(api, device);
    if (!handle) return std::nullopt;
    nvml::Memory info{};
    const nvml::Status rc = api.memory_info(handle, &info);
    if (!nvml_available_status(rc)) {
        api.note_unavailable(rc);
        return std::nullopt;
    }
    if (!info.total || info.free > info.total || info.used > info.total) {
        throw std::runtime_error("invalid NVML memory reading");
    }
    return NvmlMemReading{
        .free_bytes = checked::narrow<std::size_t>(info.free),
        .used_bytes = checked::narrow<std::size_t>(info.used),
        .total_bytes = checked::narrow<std::size_t>(info.total),
    };
}

struct ExternalBaseline {
    std::size_t bytes = 0;
    bool pre_context = false;
};

struct ExternalBaselineStore {
    std::mutex mu;
    std::unordered_map<int, ExternalBaseline> baselines;
};

ExternalBaselineStore& external_baseline_store() noexcept {
    static ExternalBaselineStore store;
    return store;
}

std::optional<ExternalBaseline> lookup_external_baseline(int device) noexcept {
    auto& store = external_baseline_store();
    std::lock_guard lock(store.mu);
    const auto it = store.baselines.find(device);
    if (it == store.baselines.end()) return std::nullopt;
    return it->second;
}

std::size_t record_or_get_external_baseline(int device, std::size_t initial_external_bytes,
                                            bool record, bool pre_context = false) noexcept {
    auto& store = external_baseline_store();
    std::lock_guard lock(store.mu);
    const auto it = store.baselines.find(device);
    if (it != store.baselines.end()) return it->second.bytes;
    if (record) {
        store.baselines.emplace(device, ExternalBaseline{initial_external_bytes, pre_context});
        return initial_external_bytes;
    }
    return 0;
}

DeviceVramInfo query_vram_locked(int device) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        throw std::invalid_argument("invalid CUDA device ordinal " + std::to_string(device));
    }
    snapshot_external_vram_baseline(device);
    DeviceScope scope(device);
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
    const auto nvml_free = nvml_free_bytes(device);
    int integrated = 0;
    const bool is_uma =
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) == cudaSuccess &&
        integrated != 0;
    if (!is_uma) (void)cudaGetLastError();
    const bool is_wddm = !is_uma && detail::is_wddm_device(device);
    const std::size_t clamped_nvml =
        nvml_free ? std::min(*nvml_free, info.total_bytes) : std::size_t{0};
    return mem::physical_free_vram_bytes(info.free_bytes, clamped_nvml, nvml_free.has_value(),
                                         is_wddm, is_uma);
}

std::optional<std::size_t> process_usage_bytes_for(int device, std::size_t min_owned_bytes) {
    const nvml::Client& api = nvml::client();
    if (!api.has_compute_running_processes() && !api.has_graphics_running_processes()) {
        return {};
    }
    const nvml::Handle handle = lookup_nvml_device(api, device);
    if (!handle) return {};
    return api.process_usage_bytes(handle, os::process_id(), min_owned_bytes);
}

Reading sample_device(int device, std::size_t owned_bytes, bool is_unified_memory) {
    const auto info = query_vram_locked(device);
    const auto nvml_mem = query_nvml_memory(device);
    const bool is_wddm = !is_unified_memory && detail::is_wddm_device(device);
    const std::size_t nvml_free =
        nvml_mem ? std::min(nvml_mem->free_bytes, info.total_bytes) : std::size_t{0};
    const std::size_t reported_free = mem::physical_free_vram_bytes(
        info.free_bytes, nvml_free, nvml_mem.has_value(), is_wddm, is_unified_memory);
    auto nvml_proc = process_usage_bytes_for(device, owned_bytes);
    if (!nvml_proc && !is_unified_memory && nvml_mem) {
        if (const auto pre = lookup_external_baseline(device); pre && pre->pre_context) {
            nvml_proc = std::max(owned_bytes, mem::sat_sub(nvml_mem->used_bytes, pre->bytes));
        }
    }
    const std::size_t device_used = mem::sat_sub(info.total_bytes, reported_free);
    const std::size_t baseline =
        record_or_get_external_baseline(device, device_used, owned_bytes == 0);
    const std::size_t host_total = is_unified_memory ? os::ram_total_bytes() : 0;
    return mem::observe_device_reading(mem::DeviceObservationInput{
        .cuda_free_bytes = info.free_bytes,
        .nvml_free_bytes = nvml_mem ? std::optional<std::size_t>{nvml_free} : std::nullopt,
        .total_bytes = info.total_bytes,
        .owned_bytes = owned_bytes,
        .nvml_process_usage_bytes = nvml_proc,
        .external_baseline_used_bytes = baseline,
        .graph_pool_reserved_bytes = query_graph_pool_reserved_bytes(device),
        .default_mempool_reserved_bytes = query_default_mempool_reserved_bytes(device),
        .is_wddm = is_wddm,
        .is_unified_memory = is_unified_memory,
        .host_total_ram_bytes = host_total,
    });
}

Limit probe_device_limit(Resource resource) {
    if (resource.kind != ResourceKind::device) throw std::invalid_argument("missing resource");
    int integrated = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, resource.id));
    const bool is_uma = integrated != 0;
    const auto reading = sample_device(resource.id, 0, is_uma);
    return {resource,
            Account{.free_bytes = reading.free_bytes,
                    .cap_bytes = reading.cap_bytes,
                    .observed_used_bytes = reading.accounted_used_bytes.value_or(reading.used_bytes)},
            true,
            is_uma};
}

constexpr std::array k_host_scopes{Resource{ResourceKind::ram}, Resource{ResourceKind::commit},
                                    Resource{ResourceKind::pin}, Resource{ResourceKind::cgroup}};

std::optional<Reading> observe_host(const Limit& limit, const os::HostCapacity& host) {
    const auto& mem_info = host.memory;
    if (!mem_info.total_bytes || limit.resource.id != 0) return {};
    const auto kind = limit.resource.kind;
    const auto owned = limit.account.owned_bytes;
    const auto remaining = mem_info.total_bytes > owned ? mem_info.total_bytes - owned : 0;
    if (kind == ResourceKind::ram) {
        return Reading{.free_bytes = std::min(mem_info.available_bytes, remaining),
                       .cap_bytes = mem_info.total_bytes};
    }
    if (kind == ResourceKind::commit) return Reading{.free_bytes = mem_info.commit_available_bytes};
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
        mem::PinBudgetInput in{};
        in.total_ram_bytes = mem_info.total_bytes;
        in.available_ram_bytes = mem_info.available_bytes;
        in.effective_available_ram_bytes = mem_info.effective_available_bytes();
        in.commit_available_bytes = mem_info.commit_available_bytes;
        in.pinned_bytes = owned;
        in.pin_limit_bytes = host.pin_limit_bytes;
        in.pin_headroom_bytes = host.pin_headroom_bytes;
        in.has_pin_limit_override = os::has_host_pin_limit_override();
        in.is_windows = os::k_is_windows;
        in.is_wddm_host = os::is_wddm_host() || os::k_is_windows;
        in.is_unified_memory = false;
        const mem::HostPinBudget budget = mem::compute_pin_budget(in);
        return Reading{.free_bytes = std::min(budget.usable_bytes, remaining),
                       .cap_bytes = budget.effective_cap_bytes};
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
        clear_nonfatal_error();
        return {};
    }
}

std::size_t available_vram_above_floor(int device, std::size_t floor_bytes) {
    if (device == -1) CUDA_CHECK(cudaGetDevice(&device));
    auto& ledger = memory_ledger();
    const Resource target{ResourceKind::device, device};
    if (const auto probed = ledger.probe(target)) {
        ledger.refresh(observe_memory, false, std::span(&target, 1));
        const auto current = ledger.probe(target).value();
        return current.account.headroom_bytes(floor_bytes);
    }
    const auto free_bytes = free_device_bytes(device);
    return free_bytes > floor_bytes ? free_bytes - floor_bytes : 0;
}

std::optional<std::size_t> try_available_vram_above_floor(int device,
                                                          std::size_t floor_bytes) noexcept {
    try {
        return available_vram_above_floor(device, floor_bytes);
    } catch (...) {
        clear_nonfatal_error();
        return std::nullopt;
    }
}

std::size_t available_ram_above_floor(std::size_t floor_bytes) noexcept {
    try {
        (void)refresh_host_memory();
        return mem::available_ram_above_floor(&memory_ledger(), os::host_mem_info(), floor_bytes);
    } catch (...) {
        return mem::available_ram_above_floor(nullptr, os::host_mem_info(), floor_bytes);
    }
}

std::size_t graph_pool_reserved_bytes(int device) noexcept {
    if (device == -1) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            clear_nonfatal_error();
            return 0;
        }
    }
    return query_graph_pool_reserved_bytes(device);
}

void snapshot_external_vram_baseline(int device) noexcept {
    if (device < 0 || lookup_external_baseline(device).has_value()) return;
    try {
        if (const auto nvml_mem = query_nvml_memory(device)) {
            (void)record_or_get_external_baseline(device, nvml_mem->used_bytes, true, true);
        }
    } catch (...) {
        clear_nonfatal_error();
    }
}

std::optional<std::size_t> nvml_free_bytes(int device) {
    const auto nvml_mem = query_nvml_memory(device);
    return nvml_mem ? std::optional<std::size_t>{nvml_mem->free_bytes} : std::nullopt;
}

std::optional<std::size_t> process_usage_bytes(int device) {
    if (const auto nvml_proc = process_usage_bytes_for(device, 0)) return nvml_proc;
    const auto baseline = lookup_external_baseline(device);
    if (!baseline || !baseline->pre_context) return std::nullopt;
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess ||
        integrated != 0) {
        (void)cudaGetLastError();
        return std::nullopt;
    }
    const auto nvml_mem = query_nvml_memory(device);
    if (!nvml_mem) return std::nullopt;
    return mem::sat_sub(nvml_mem->used_bytes, baseline->bytes);
}

std::optional<Reading> observe_memory(const Limit& limit) {
    const auto id = limit.resource;
    if (id.kind == ResourceKind::device) {
        return sample_device(id.id, limit.account.owned_bytes, limit.is_unified_memory);
    }
    return observe_host(limit, os::host_capacity());
}

mem::Ledger& memory_ledger() {
    static mem::Ledger ledger([] {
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
    }(), probe_device_limit);
    return ledger;
}

std::size_t refresh_host_memory() {
    auto& ledger = memory_ledger();
    const bool has_cgroup = ledger.probe({ResourceKind::cgroup}).has_value();
    const auto scopes = std::span(k_host_scopes).first(k_host_scopes.size() - !has_cgroup);
    std::optional<os::HostCapacity> host;
    ledger.refresh([&](const Limit& limit) {
        if (!host) host = os::host_capacity();
        return observe_host(limit, *host);
    }, false, scopes);
    return host->pin_headroom_bytes;
}

}  // namespace seppia::cuda

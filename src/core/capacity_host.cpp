#include "core/capacity_host.h"

#include "seppia/gpu_facts.h"
#include "seppia/vram.h"

#include <algorithm>
#include <array>
#include <limits>

namespace seppia::gpu {

bool has_sm120a_image(int cc) noexcept {
#if defined(SEPPIA_HAS_SM120F)
    return cc >= 120 && cc < 130;
#elif defined(SEPPIA_HAS_SM120A)
    return
#if defined(SEPPIA_HAS_SM120A_ARCH)
        (cc == 120) ||
#endif
#if defined(SEPPIA_HAS_SM121A_ARCH)
        (cc == 121) ||
#endif
        false;
#else
    (void)cc;
    return false;
#endif
}

}  // namespace seppia::gpu

namespace seppia::cuda {

admission::Reading observe_device_reading(const DeviceObservationInput& in) noexcept {
    const std::size_t pool_reserved =
        vram::sat_add(in.graph_pool_reserved_bytes, in.default_mempool_reserved_bytes);
    const std::size_t owned_plus_pools = vram::sat_add(in.owned_bytes, pool_reserved);
    const std::size_t device_used = vram::sat_sub(in.total_bytes, in.reported_free_bytes);
    const std::size_t fallback_used =
        (!in.is_unified_memory && in.external_baseline_used_bytes.has_value())
            ? vram::sat_sub(device_used, *in.external_baseline_used_bytes)
            : owned_plus_pools;
    const std::size_t observed_used =
        in.nvml_process_usage_bytes.has_value()
            ? std::max(*in.nvml_process_usage_bytes, owned_plus_pools)
            : std::max(fallback_used, owned_plus_pools);
    const std::size_t cap = (in.is_unified_memory && in.host_total_ram_bytes > 0)
                                ? std::min(in.total_bytes, in.host_total_ram_bytes)
                                : in.total_bytes;
    const std::size_t remaining = vram::sat_sub(cap, std::max(in.owned_bytes, observed_used));
    return admission::Reading{
        .free_bytes = std::min(in.reported_free_bytes, remaining),
        .cap_bytes = cap,
        .used_bytes = observed_used,
    };
}

}  // namespace seppia::cuda

namespace seppia::admission {

std::size_t available_ram_above_floor(const Ledger* ledger, const os::HostMemInfo& mem,
                                      std::size_t floor_bytes) noexcept {
    const std::size_t raw_avail = vram::sat_sub(mem.effective_available_bytes(), floor_bytes);
    if (ledger == nullptr) return raw_avail;

    constexpr std::array<Resource, 3> k_scopes{{
        Resource{ResourceKind::ram},
        Resource{ResourceKind::commit},
        Resource{ResourceKind::cgroup},
    }};
    std::size_t headroom = std::numeric_limits<std::size_t>::max();
    bool saw_scope = false;
    for (const Resource scope : k_scopes) {
        const auto inspected = ledger->inspect(scope);
        if (!inspected) continue;
        saw_scope = true;
        if (!inspected->is_resolved) return 0;
        const Account& account = inspected->account;
        const std::size_t avail = vram::sat_add(account.free_bytes, account.returned_bytes);
        const std::size_t effective_floor = std::max(account.floor_bytes, floor_bytes);
        const std::size_t committed = vram::sat_add(
            effective_floor, vram::sat_add(account.charged_bytes, account.pending_bytes));
        std::size_t scope_headroom = vram::sat_sub(avail, committed);
        if (account.cap_bytes) {
            const std::size_t owned = vram::sat_add(
                std::max(account.owned_bytes, account.observed_used_bytes),
                account.pending_owned_bytes);
            scope_headroom = std::min(scope_headroom, vram::sat_sub(*account.cap_bytes, owned));
        }
        headroom = std::min(headroom, scope_headroom);
    }
    if (!saw_scope) return raw_avail;
    return mem.total_bytes > 0 ? std::min(headroom, raw_avail) : headroom;
}

}  // namespace seppia::admission

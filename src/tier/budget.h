#pragma once

#include "seppia/vram.h"

#include <algorithm>
#include <cstddef>
#include <optional>

namespace seppia::tier::detail {

constexpr std::size_t align_down_pages(std::size_t bytes, std::size_t page_bytes) noexcept {
    if (page_bytes == 0) return bytes;
    return (bytes / page_bytes) * page_bytes;
}

struct AutoHostBudgetInput {
    HostMemInfo mem{};
    std::size_t currently_pinned_bytes = 0;
    std::size_t pin_limit_bytes = 0;
    std::size_t pin_headroom_bytes = 0;
    std::size_t page_bytes = 4096;
    std::size_t full_snapshot_bytes = 0;
    std::optional<std::size_t> planned_budget_bytes;
    bool has_pin_limit_override = false;
    bool is_windows = false;
};

constexpr std::size_t resolve_auto_host_budget(const AutoHostBudgetInput& in) noexcept {
    if (in.planned_budget_bytes.has_value() && *in.planned_budget_bytes == 0) return 0;
    const std::size_t pin_cap = vram::probe_host_budget(
        in.mem, in.currently_pinned_bytes, in.pin_limit_bytes, in.pin_headroom_bytes,
        in.has_pin_limit_override, in.is_windows, false);
    if (in.planned_budget_bytes.has_value()) {
        return align_down_pages(std::min(*in.planned_budget_bytes, pin_cap), in.page_bytes);
    }
    const std::size_t avail_pin_bytes = vram::avail_pin_for_host_kv(pin_cap);
    return vram::auto_host_kv_budget_bytes(in.mem.total_bytes, in.currently_pinned_bytes,
                                           avail_pin_bytes, in.full_snapshot_bytes, in.page_bytes);
}

}  // namespace seppia::tier::detail

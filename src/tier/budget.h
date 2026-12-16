#pragma once

#include "core/math.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <string>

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
    const std::size_t two_snap = vram::sat_add(in.full_snapshot_bytes, in.full_snapshot_bytes);
    const std::size_t quarter_cap = std::min(in.mem.total_bytes / 4, std::size_t{32} << 30);
    return align_down_pages(std::min(pin_cap, std::max(two_snap, quarter_cap)), in.page_bytes);
}

constexpr std::size_t step_auto_host_bytes(std::size_t current_bytes,
                                           std::size_t full_snapshot_bytes,
                                           std::size_t page_bytes) noexcept {
    if (current_bytes == 0) return 0;
    const std::size_t min_bytes =
        full_snapshot_bytes > 0
            ? (page_bytes > 0 && full_snapshot_bytes <=
                                     std::numeric_limits<std::size_t>::max() - (page_bytes - 1)
                   ? math::align_up(full_snapshot_bytes, page_bytes)
                   : full_snapshot_bytes)
            : page_bytes;
    if (current_bytes <= min_bytes) return 0;
    const std::size_t stepped = align_down_pages((current_bytes / 4) * 3, page_bytes);
    if (stepped >= current_bytes) return 0;
    if (stepped < min_bytes) return min_bytes;
    return stepped;
}

template <class TryFn>
auto retry_auto_host(std::size_t initial_budget_bytes, std::size_t full_snapshot_bytes,
                     std::size_t page_bytes, TryFn&& try_alloc,
                     std::size_t* chosen_budget_bytes = nullptr,
                     std::string* last_error = nullptr)
    -> decltype(try_alloc(initial_budget_bytes)) {
    if (last_error) last_error->clear();
    std::size_t budget_bytes = align_down_pages(initial_budget_bytes, page_bytes);
    while (budget_bytes > 0) {
        try {
            auto result = try_alloc(budget_bytes);
            if (chosen_budget_bytes) *chosen_budget_bytes = budget_bytes;
            return result;
        } catch (const std::exception& e) {
            if (last_error) *last_error = e.what();
        }
        budget_bytes = step_auto_host_bytes(budget_bytes, full_snapshot_bytes, page_bytes);
    }
    if (chosen_budget_bytes) *chosen_budget_bytes = 0;
    return {};
}

}  // namespace seppia::tier::detail

#pragma once

#include "core/math.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <limits>
#include <string>

namespace seppia::tier::detail {

struct AutoHostInputs {
    std::size_t ram_total_bytes = 0;
    std::size_t ram_available_bytes = 0;
    std::size_t pin_limit_bytes = 0;
    std::size_t pinned_bytes = 0;
    std::size_t full_snapshot_bytes = 0;
    std::size_t page_bytes = 4096;
};

constexpr std::size_t align_down_pages(std::size_t bytes, std::size_t page_bytes) noexcept {
    if (page_bytes == 0) return bytes;
    return (bytes / page_bytes) * page_bytes;
}

constexpr std::size_t auto_host_bytes(const AutoHostInputs& in) noexcept {
    constexpr std::size_t k_fallback_ram_bytes = std::size_t{16} << 30;
    constexpr std::size_t k_32_gib = std::size_t{32} << 30;
    constexpr std::size_t k_auto_ram_headroom_bytes = std::size_t{2} << 30;

    const std::size_t ram = in.ram_total_bytes > 0 ? in.ram_total_bytes : k_fallback_ram_bytes;
    const auto unpinned = [&](std::size_t cap) noexcept {
        return cap > in.pinned_bytes ? cap - in.pinned_bytes : std::size_t{0};
    };
    const std::size_t half_ram = unpinned(std::min(ram / 2, in.pin_limit_bytes));
    const std::size_t quarter_cap = unpinned(std::min(ram / 4, k_32_gib));
    const std::size_t two_full =
        in.full_snapshot_bytes > std::numeric_limits<std::size_t>::max() / 2
            ? half_ram
            : 2 * in.full_snapshot_bytes;
    std::size_t budget_bytes = std::min(std::max(two_full, quarter_cap), half_ram);
    if (in.ram_available_bytes > 0) {
        const std::size_t avail_cap = in.ram_available_bytes > k_auto_ram_headroom_bytes
                                          ? in.ram_available_bytes - k_auto_ram_headroom_bytes
                                          : in.ram_available_bytes / 2;
        budget_bytes = std::min(budget_bytes, avail_cap);
    }
    return align_down_pages(budget_bytes, in.page_bytes);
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

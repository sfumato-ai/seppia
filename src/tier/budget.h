#pragma once

#include "seppia/mem.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <optional>

namespace seppia::tier::detail {

constexpr std::size_t align_down_pages(std::size_t bytes, std::size_t page_bytes) noexcept {
    if (page_bytes == 0) return bytes;
    return (bytes / page_bytes) * page_bytes;
}

constexpr std::size_t pick_host_stage_bytes(std::size_t total_bytes,
                                            std::size_t avail_pin_bytes) noexcept {
    if (total_bytes == 0 || avail_pin_bytes == 0) return 0;
    constexpr std::size_t k_min_stage_bytes = std::size_t{4} << 20;
    constexpr std::size_t k_max_stage_bytes = std::size_t{256} << 20;
    const std::size_t scaled_bytes = std::bit_floor(avail_pin_bytes / 32);
    const std::size_t clamped_bytes =
        std::clamp(scaled_bytes, k_min_stage_bytes, k_max_stage_bytes);
    return std::min(total_bytes, std::min(avail_pin_bytes, clamped_bytes));
}

constexpr std::size_t pick_bg_park_budget_bytes(
    std::size_t effective_avail_ram_bytes) noexcept {
    constexpr std::size_t k_min_bg_park_bytes = std::size_t{256} << 20;
    constexpr std::size_t k_max_bg_park_bytes = std::size_t{1} << 30;
    return std::clamp(effective_avail_ram_bytes / 16, k_min_bg_park_bytes, k_max_bg_park_bytes);
}

constexpr std::size_t pick_bg_park_budget_after_alloc_bytes(
    std::size_t avail_after_alloc_bytes, std::size_t blob_bytes) noexcept {
    return pick_bg_park_budget_bytes(mem::sat_add(avail_after_alloc_bytes, blob_bytes));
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
    bool is_wddm_host = false;
    std::optional<std::size_t> platform_pin_budget_bytes = std::nullopt;
};

constexpr std::size_t plan_auto_host_budget(const AutoHostBudgetInput& in) noexcept {
    if (in.planned_budget_bytes.has_value() && *in.planned_budget_bytes == 0) return 0;
    const std::size_t pin_cap = mem::probe_host_budget(
        in.mem, in.currently_pinned_bytes, in.pin_limit_bytes, in.pin_headroom_bytes,
        in.has_pin_limit_override, in.is_windows, in.is_wddm_host || in.is_windows, false,
        in.platform_pin_budget_bytes);
    if (in.planned_budget_bytes.has_value()) {
        return align_down_pages(std::min(*in.planned_budget_bytes, pin_cap), in.page_bytes);
    }
    const std::size_t avail_pin_bytes = mem::avail_pin_for_host_kv(pin_cap);
    return mem::auto_host_kv_budget_bytes(in.mem.total_bytes, in.currently_pinned_bytes,
                                          avail_pin_bytes, in.full_snapshot_bytes, in.page_bytes);
}

}  // namespace seppia::tier::detail

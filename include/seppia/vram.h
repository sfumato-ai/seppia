#pragma once

#include "seppia/memory_cost.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>

namespace seppia::vram {

inline constexpr std::size_t k_min_safety_bytes = std::size_t{128} << 20;
inline constexpr std::size_t k_max_safety_bytes = std::size_t{512} << 20;

constexpr std::optional<std::size_t> align_pin_bytes(std::size_t bytes,
                                                     std::size_t page_bytes) noexcept {
    if (bytes == 0 || page_bytes == 0) return std::nullopt;
    const auto remainder = bytes % page_bytes;
    const auto padding = remainder == 0 ? 0 : page_bytes - remainder;
    if (padding > k_size_max - bytes) return std::nullopt;
    return bytes + padding;
}

constexpr std::size_t pin_charge(std::size_t bytes, std::size_t page_bytes) noexcept {
    return bytes == 0 ? 0 : align_pin_bytes(bytes, page_bytes).value_or(k_size_max);
}

constexpr std::size_t mul_div_floor(std::size_t val, std::size_t num, std::size_t den) noexcept {
    if (den == 0 || val == 0 || num == 0) return 0;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    const std::size_t q = val / den;
    const std::size_t r = val % den;
    if (q > k_max / num) return k_max;
    const std::size_t high = q * num;
    std::size_t rem_div = 0;
    if (r <= k_max / num) {
        rem_div = (r * num) / den;
    } else {
        std::size_t acc_q = 0;
        std::size_t acc_r = 0;
        std::size_t cur_q = 0;
        std::size_t cur_r = r;
        std::size_t m = num;
        while (m > 0) {
            if ((m & 1u) != 0u) {
                acc_q = sat_add(acc_q, cur_q);
                if (acc_r >= den - cur_r) {
                    acc_q = sat_add(acc_q, 1);
                    acc_r -= (den - cur_r);
                } else {
                    acc_r += cur_r;
                }
            }
            m >>= 1;
            if (m > 0) {
                cur_q = sat_add(cur_q, cur_q);
                if (cur_r >= den - cur_r) {
                    cur_q = sat_add(cur_q, 1);
                    cur_r -= (den - cur_r);
                } else {
                    cur_r += cur_r;
                }
            }
        }
        rem_div = acc_q;
    }
    return sat_add(high, rem_div);
}

constexpr std::size_t safety_bytes(std::size_t raw_bytes) noexcept {
    return std::clamp(raw_bytes / 16, k_min_safety_bytes, k_max_safety_bytes);
}

constexpr std::size_t wddm_steady_floor_bytes(std::size_t vram_bytes) noexcept {
    if (vram_bytes < (std::size_t{6} << 30)) return std::size_t{448} << 20;
    if (vram_bytes < (std::size_t{10} << 30)) return std::size_t{640} << 20;
    if (vram_bytes < (std::size_t{15} << 30)) return std::size_t{960} << 20;
    return std::size_t{1280} << 20;
}

constexpr std::size_t steady_floor_bytes(
    bool is_wddm, std::size_t vram_bytes,
    std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
    if (explicit_reserve_bytes.has_value()) return *explicit_reserve_bytes;
    return is_wddm ? wddm_steady_floor_bytes(vram_bytes) : k_min_safety_bytes;
}

constexpr std::size_t startup_floor_bytes(
    bool is_wddm, std::size_t usable_free_bytes, std::size_t vram_bytes,
    std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
    if (explicit_reserve_bytes.has_value()) return *explicit_reserve_bytes;
    const std::size_t startup = safety_bytes(usable_free_bytes);
    const std::size_t steady = steady_floor_bytes(is_wddm, vram_bytes);
    return startup > steady ? startup : steady;
}

constexpr std::size_t budget_from_raw(std::size_t raw_bytes) noexcept {
    return sat_sub(raw_bytes, safety_bytes(raw_bytes));
}

constexpr std::size_t usable_above_floor(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes,
                                         bool has_nvml_free, std::size_t floor_bytes) noexcept {
    const std::size_t free_bytes =
        has_nvml_free ? std::min(cuda_free_bytes, nvml_free_bytes) : cuda_free_bytes;
    return sat_sub(free_bytes, floor_bytes);
}

constexpr std::size_t usable_above_floor_uma(std::size_t cuda_free_bytes,
                                             std::size_t nvml_free_bytes, bool has_nvml_free,
                                             std::size_t host_effective_avail_bytes,
                                             bool is_unified_memory,
                                             std::size_t floor_bytes) noexcept {
    std::size_t free_bytes =
        has_nvml_free ? std::min(cuda_free_bytes, nvml_free_bytes) : cuda_free_bytes;
    if (is_unified_memory) free_bytes = std::min(free_bytes, host_effective_avail_bytes);
    return sat_sub(free_bytes, floor_bytes);
}

constexpr std::size_t usable_from_free(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes,
                                       bool has_nvml_free, std::size_t owned_bytes,
                                       std::size_t cap_bytes,
                                       std::size_t fixed_bytes = 0) noexcept {
    const std::size_t free_bytes =
        has_nvml_free ? std::min(cuda_free_bytes, nvml_free_bytes) : cuda_free_bytes;
    return usable_with_floor(free_bytes, safety_bytes(free_bytes), cap_bytes, fixed_bytes,
                             owned_bytes);
}

inline constexpr int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                                  std::span<const std::size_t> extra_block_bytes = {}) noexcept {
    std::size_t acc_bytes = 0;
    int resident = 0;
    for (std::size_t i = 0; i < block_bytes.size(); ++i) {
        const std::size_t extra = i < extra_block_bytes.size() ? extra_block_bytes[i] : 0;
        const std::size_t need_bytes = sat_add(block_bytes[i], extra);
        const std::size_t next_bytes = sat_add(acc_bytes, need_bytes);
        if (next_bytes > avail_bytes) break;
        acc_bytes = next_bytes;
        resident = static_cast<int>(i) + 1;
    }
    return resident;
}

constexpr std::size_t host_pin_headroom_bytes(std::size_t total_ram_bytes,
                                              std::size_t pin_headroom_bytes,
                                              bool is_wddm_host) noexcept {
    if (total_ram_bytes == 0) return 0;
    constexpr std::size_t k_small_host_bytes = std::size_t{4} << 30;
    if (total_ram_bytes < k_small_host_bytes) {
        return std::max(pin_headroom_bytes, total_ram_bytes / 4);
    }
    if (is_wddm_host) {
        constexpr std::size_t k_wddm_min_headroom_bytes = std::size_t{2} << 30;
        constexpr std::size_t k_wddm_max_headroom_bytes = std::size_t{4} << 30;
        return std::max(pin_headroom_bytes,
                        std::clamp(total_ram_bytes / 8, k_wddm_min_headroom_bytes,
                                   k_wddm_max_headroom_bytes));
    }
    constexpr std::size_t k_linux_min_headroom_bytes = std::size_t{1} << 30;
    constexpr std::size_t k_linux_max_headroom_bytes = std::size_t{2} << 30;
    return std::max(pin_headroom_bytes,
                    std::clamp(total_ram_bytes / 16, k_linux_min_headroom_bytes,
                               k_linux_max_headroom_bytes));
}

constexpr std::size_t probe_host_budget(
    const HostMemInfo& mem, std::size_t pinned_bytes, std::size_t pin_limit_bytes,
    std::size_t pin_headroom_bytes, bool has_pin_limit_override, bool is_windows,
    bool is_wddm_host, bool is_unified_memory,
    std::optional<std::size_t> platform_pin_budget_bytes = std::nullopt) noexcept {
    if (is_unified_memory) return 0;
    const std::size_t pin_rem_bytes = sat_sub(pin_limit_bytes, pinned_bytes);
    const std::size_t avail_headroom_bytes =
        host_pin_headroom_bytes(mem.total_bytes, pin_headroom_bytes, is_wddm_host);
    if (is_windows) {
        constexpr std::size_t k_win_commit_cap_bytes = std::size_t{4352} << 20;
        const std::size_t commit_headroom_bytes =
            std::min(k_win_commit_cap_bytes, mem.total_bytes / 4);
        const std::size_t avail_cap_bytes =
            std::min(sat_sub(mem.available_bytes, avail_headroom_bytes),
                     sat_sub(mem.commit_available_bytes, commit_headroom_bytes));
        std::size_t cap_bytes = std::min(avail_cap_bytes, pin_rem_bytes);
        if (!has_pin_limit_override && platform_pin_budget_bytes.has_value()) {
            cap_bytes = std::min(cap_bytes, *platform_pin_budget_bytes);
        }
        return cap_bytes;
    }
    std::size_t cap_bytes =
        std::min(pin_rem_bytes, sat_sub(mem.effective_available_bytes(), avail_headroom_bytes));
    if (!has_pin_limit_override && platform_pin_budget_bytes.has_value()) {
        cap_bytes = std::min(cap_bytes, *platform_pin_budget_bytes);
    }
    return cap_bytes;
}

constexpr std::size_t probe_host_budget(const HostMemInfo& mem, std::size_t pinned_bytes,
                                        std::size_t pin_limit_bytes,
                                        std::size_t pin_headroom_bytes,
                                        bool has_pin_limit_override, bool is_windows,
                                        bool is_unified_memory) noexcept {
    return probe_host_budget(mem, pinned_bytes, pin_limit_bytes, pin_headroom_bytes,
                             has_pin_limit_override, is_windows, is_windows, is_unified_memory,
                             std::nullopt);
}

inline constexpr std::size_t k_host_kv_runtime_pin_reserve_bytes = std::size_t{256} << 20;

constexpr std::size_t avail_pin_for_host_kv(std::size_t avail_pin_bytes) noexcept {
    const std::size_t reserve_bytes =
        std::min(avail_pin_bytes / 4, k_host_kv_runtime_pin_reserve_bytes);
    return sat_sub(avail_pin_bytes, reserve_bytes);
}

constexpr std::size_t auto_host_kv_budget_bytes(std::size_t total_ram_bytes,
                                                std::size_t pinned_bytes,
                                                std::size_t avail_pin_bytes,
                                                std::size_t full_snapshot_bytes,
                                                std::size_t page_bytes) noexcept {
    const std::size_t two_snap = sat_add(full_snapshot_bytes, full_snapshot_bytes);
    const std::size_t half_cap = sat_sub(total_ram_bytes / 2, pinned_bytes);
    const std::size_t capped = std::min(avail_pin_bytes, std::max(two_snap, half_cap));
    return page_bytes > 0 ? (capped / page_bytes) * page_bytes : capped;
}

constexpr std::size_t host_table_ram_headroom_bytes(const HostMemInfo& mem) noexcept {
    if (mem.total_bytes == 0) return 0;
    return std::clamp(mem.total_bytes / 8, std::size_t{1} << 30, std::size_t{4} << 30);
}

struct HostTableCacheChoice {
    std::size_t bytes = 0;
    std::size_t unclamped_bytes = 0;
    bool clamped = false;
};

constexpr HostTableCacheChoice resolve_host_table_cache_bytes(
    std::size_t table_bytes, std::optional<std::size_t> requested,
    const HostMemInfo& mem) noexcept {
    constexpr std::size_t k_min_bytes = std::size_t{64} << 20;
    if (table_bytes == 0) return {};
    const std::size_t reserve_bytes = host_table_ram_headroom_bytes(mem);
    const std::size_t spare_bytes = sat_sub(mem.effective_available_bytes(), reserve_bytes);
    if (requested.has_value()) {
        if (*requested == 0) return {};
        const std::size_t want_bytes = std::min(*requested, table_bytes);
        if (mem.total_bytes > 0 && want_bytes > spare_bytes) {
            return {spare_bytes, want_bytes, true};
        }
        return {want_bytes, want_bytes, false};
    }
    if (mem.total_bytes == 0) return {};
    const std::size_t budget_bytes = std::min(spare_bytes / 4, table_bytes);
    return budget_bytes >= k_min_bytes ? HostTableCacheChoice{budget_bytes, budget_bytes, false}
                                       : HostTableCacheChoice{};
}

constexpr std::size_t choose_vram_park_bounce_bytes(std::size_t full_snapshot_bytes,
                                                    std::size_t vram_headroom_bytes) noexcept {
    if (full_snapshot_bytes == 0) return 0;
    constexpr std::size_t k_min_bounce_bytes = std::size_t{16} << 20;
    constexpr std::size_t k_max_bounce_bytes = std::size_t{64} << 20;
    const std::size_t cap_bytes =
        std::clamp(vram_headroom_bytes / 64, k_min_bounce_bytes, k_max_bounce_bytes);
    return std::min(full_snapshot_bytes, cap_bytes);
}

}  // namespace seppia::vram

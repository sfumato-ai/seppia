#pragma once

#include <cstddef>

namespace seppia {
namespace vram {

inline constexpr std::size_t k_size_max = static_cast<std::size_t>(-1);
inline constexpr std::size_t k_ctx_overhead_bytes = 450u << 20;

constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept {
    return a > k_size_max - b ? k_size_max : a + b;
}

constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept {
    return a > b ? a - b : static_cast<std::size_t>(0);
}

constexpr std::size_t budget_floor_bytes(std::size_t initial_free_bytes,
                                         std::size_t budget_bytes) noexcept {
    if (budget_bytes == 0) return 0;
    return sat_sub(initial_free_bytes, sat_sub(budget_bytes, k_ctx_overhead_bytes));
}

constexpr std::size_t effective_floor_bytes(std::size_t os_floor_bytes,
                                            std::size_t initial_free_bytes,
                                            std::size_t budget_bytes) noexcept {
    const std::size_t floor = budget_floor_bytes(initial_free_bytes, budget_bytes);
    return floor > os_floor_bytes ? floor : os_floor_bytes;
}

constexpr std::size_t usable_with_floor(std::size_t hw_bytes, std::size_t os_floor,
                                        std::size_t cap_bytes,
                                        std::size_t fixed_bytes = 0) noexcept {
    const std::size_t hw_limit = sat_sub(hw_bytes, os_floor);
    const std::size_t cap_limit =
        cap_bytes > 0 ? sat_sub(cap_bytes, k_ctx_overhead_bytes) : hw_limit;
    return sat_sub(hw_limit < cap_limit ? hw_limit : cap_limit, fixed_bytes);
}

constexpr std::size_t phase_peak(std::size_t transient, std::size_t scratch,
                                 std::size_t initial_kv) noexcept {
    const std::size_t steady = sat_add(scratch, initial_kv);
    return transient > steady ? transient : steady;
}

constexpr bool fits(std::size_t budget, std::size_t weights, std::size_t experts,
                    std::size_t runtime, std::size_t shared_host) noexcept {
    return weights <= budget && experts <= budget - weights &&
           runtime <= budget - weights - experts &&
           shared_host <= budget - weights - experts - runtime;
}

}  // namespace vram

namespace gpu {

inline constexpr int k_kv_grow_steady_tokens = 8192;

constexpr std::size_t unbacked_growth_bytes(std::size_t target, std::size_t mapped,
                                            std::size_t reclaimable) noexcept {
    return vram::sat_sub(vram::sat_sub(target, mapped), reclaimable);
}

}  // namespace gpu
}  // namespace seppia

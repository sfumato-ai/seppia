#pragma once

#include <cstddef>

namespace seppia {
namespace vram {

inline constexpr std::size_t k_size_max = static_cast<std::size_t>(-1);
inline constexpr int k_kv_resident_slab_pages = 512;
inline constexpr std::size_t k_kv_resident_plane_align_bytes = 256;

constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept {
    return a > k_size_max - b ? k_size_max : a + b;
}

constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept {
    return a > b ? a - b : static_cast<std::size_t>(0);
}

constexpr std::size_t sat_mul(std::size_t a, std::size_t b) noexcept {
    return (a != 0 && b > k_size_max / a) ? k_size_max : a * b;
}

constexpr std::size_t align_up_sat(std::size_t val, std::size_t align_bytes) noexcept {
    if (align_bytes <= 1) return val;
    const std::size_t rem = val % align_bytes;
    return rem == 0 ? val : sat_add(val, align_bytes - rem);
}

constexpr std::size_t align_pin_checked_bytes(std::size_t bytes, std::size_t page_bytes) noexcept {
    if (bytes == 0 || page_bytes == 0) return 0;
    const std::size_t rem = bytes % page_bytes;
    const std::size_t pad = rem == 0 ? static_cast<std::size_t>(0) : (page_bytes - rem);
    return pad > k_size_max - bytes ? static_cast<std::size_t>(0) : (bytes + pad);
}

constexpr bool has_ram_headroom_bytes(std::size_t total_bytes, std::size_t avail_bytes,
                                      std::size_t need_bytes,
                                      std::size_t headroom_bytes) noexcept {
    return total_bytes > 0 && need_bytes > 0 && need_bytes <= avail_bytes &&
           (avail_bytes - need_bytes) >= headroom_bytes;
}

constexpr std::size_t arena_resize_peak_bytes(std::size_t old_bytes,
                                              std::size_t new_bytes) noexcept {
    return old_bytes > new_bytes ? old_bytes : new_bytes;
}

constexpr std::size_t vram_reclaim_deficit_bytes(std::size_t need_bytes,
                                                 std::size_t free_bytes) noexcept {
    return sat_sub(need_bytes, free_bytes);
}

constexpr std::size_t kv_resident_slab_count(std::size_t max_pages,
                                             std::size_t slab_pages) noexcept {
    if (max_pages == 0 || slab_pages == 0) return 0;
    return (max_pages / slab_pages) +
           ((max_pages % slab_pages) != 0 ? static_cast<std::size_t>(1) : static_cast<std::size_t>(0));
}

constexpr std::size_t kv_resident_plane_span_bytes(std::size_t slab_pages,
                                                   std::size_t page_stride_bytes,
                                                   std::size_t align_bytes) noexcept {
    return align_up_sat(sat_mul(slab_pages, page_stride_bytes), align_bytes);
}

constexpr std::size_t usable_with_floor(std::size_t free_bytes, std::size_t floor_bytes,
                                        std::size_t cap_bytes, std::size_t fixed_bytes = 0,
                                        std::size_t owned_bytes = 0) noexcept {
    const std::size_t physical = sat_sub(free_bytes, floor_bytes);
    const std::size_t remaining = cap_bytes ? sat_sub(cap_bytes, owned_bytes) : physical;
    return sat_sub(physical < remaining ? physical : remaining, fixed_bytes);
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

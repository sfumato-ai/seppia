#pragma once

#include <cstddef>

namespace seppia {
namespace vram {

inline constexpr std::size_t k_size_max = static_cast<std::size_t>(-1);
inline constexpr std::size_t k_min_safety_bytes = static_cast<std::size_t>(128) << 20;
inline constexpr std::size_t k_max_safety_bytes = static_cast<std::size_t>(512) << 20;
inline constexpr int k_kv_resident_slab_pages = 512;
inline constexpr std::size_t k_kv_resident_plane_align_bytes = 256;

constexpr std::size_t min_size(std::size_t a, std::size_t b) noexcept {
    return a < b ? a : b;
}

constexpr std::size_t max_size(std::size_t a, std::size_t b) noexcept {
    return a > b ? a : b;
}

constexpr std::size_t clamp_size(std::size_t val, std::size_t lo, std::size_t hi) noexcept {
    return val < lo ? lo : (val > hi ? hi : val);
}

constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept {
    return a > k_size_max - b ? k_size_max : a + b;
}

constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept {
    return a > b ? a - b : static_cast<std::size_t>(0);
}

constexpr std::size_t sat_mul(std::size_t a, std::size_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 prod = static_cast<unsigned __int128>(a) * b;
    return prod > k_size_max ? k_size_max : static_cast<std::size_t>(prod);
#else
    return (a != 0 && b > k_size_max / a) ? k_size_max : a * b;
#endif
}

constexpr bool is_pow2_size(std::size_t val) noexcept {
    return val != 0 && (val & (val - 1)) == 0;
}

constexpr std::size_t align_up_sat(std::size_t val, std::size_t align_bytes) noexcept {
    if (align_bytes <= 1) return val;
    const std::size_t rem =
        is_pow2_size(align_bytes) ? (val & (align_bytes - 1)) : (val % align_bytes);
    return rem == 0 ? val : sat_add(val, align_bytes - rem);
}

constexpr std::size_t align_pin_checked_bytes(std::size_t bytes, std::size_t page_bytes) noexcept {
    if (bytes == 0 || page_bytes == 0) return 0;
    const std::size_t rem =
        is_pow2_size(page_bytes) ? (bytes & (page_bytes - 1)) : (bytes % page_bytes);
    const std::size_t pad = rem == 0 ? static_cast<std::size_t>(0) : (page_bytes - rem);
    return pad > k_size_max - bytes ? static_cast<std::size_t>(0) : (bytes + pad);
}

constexpr bool has_ram_headroom_bytes(std::size_t total_bytes, std::size_t avail_bytes,
                                      std::size_t need_bytes,
                                      std::size_t headroom_bytes) noexcept {
    return total_bytes > 0 && need_bytes > 0 && need_bytes <= avail_bytes &&
           (avail_bytes - need_bytes) >= headroom_bytes;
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

constexpr std::size_t safety_bytes(std::size_t raw_bytes) noexcept {
    return clamp_size(raw_bytes / 16, k_min_safety_bytes, k_max_safety_bytes);
}

constexpr std::size_t wddm_steady_floor_bytes(std::size_t vram_bytes) noexcept {
    if (vram_bytes < (static_cast<std::size_t>(6) << 30)) return static_cast<std::size_t>(448) << 20;
    if (vram_bytes < (static_cast<std::size_t>(10) << 30)) return static_cast<std::size_t>(640) << 20;
    if (vram_bytes < (static_cast<std::size_t>(15) << 30)) return static_cast<std::size_t>(960) << 20;
    return static_cast<std::size_t>(1280) << 20;
}

constexpr std::size_t usable_with_floor(std::size_t free_bytes, std::size_t floor_bytes,
                                        std::size_t cap_bytes, std::size_t fixed_bytes = 0,
                                        std::size_t owned_bytes = 0) noexcept {
    const std::size_t physical = sat_sub(free_bytes, floor_bytes);
    const std::size_t remaining = cap_bytes ? sat_sub(cap_bytes, owned_bytes) : physical;
    return sat_sub(min_size(physical, remaining), fixed_bytes);
}

constexpr std::size_t phase_peak(std::size_t transient, std::size_t scratch,
                                 std::size_t initial_kv) noexcept {
    const std::size_t steady = sat_add(scratch, initial_kv);
    return max_size(transient, steady);
}

constexpr bool fits(std::size_t budget, std::size_t weights, std::size_t experts,
                    std::size_t runtime, std::size_t shared_host) noexcept {
    return weights <= budget && experts <= budget - weights &&
           runtime <= budget - weights - experts &&
           shared_host <= budget - weights - experts - runtime;
}

struct VramProbeInput {
    std::size_t cuda_free_bytes = 0;
    std::size_t nvml_free_bytes = 0;
    bool has_nvml_free = false;
    std::size_t total_vram_bytes = 0;
    std::size_t host_effective_avail_bytes = 0;
    bool is_wddm = false;
    bool is_unified_memory = false;
    std::size_t explicit_reserve_bytes = 0;
    bool has_explicit_reserve = false;
    std::size_t user_vram_budget_bytes = 0;
    std::size_t process_used_bytes = 0;
};

struct VramHeadroom {
    std::size_t free_bytes = 0;
    std::size_t steady_floor_bytes = 0;
    std::size_t startup_floor_bytes = 0;
    std::size_t effective_budget_bytes = 0;
    std::size_t usable_startup_bytes = 0;
    std::size_t usable_steady_bytes = 0;
};

constexpr std::size_t effective_vram_budget_bytes(
    std::size_t user_vram_budget_bytes, std::size_t process_used_bytes,
    std::size_t safety_reserve_bytes = k_min_safety_bytes) noexcept {
    if (user_vram_budget_bytes == 0) return 0;
    const std::size_t reserved = sat_add(process_used_bytes, safety_reserve_bytes);
    return max_size(static_cast<std::size_t>(1), sat_sub(user_vram_budget_bytes, reserved));
}

constexpr VramHeadroom compute_headroom(VramProbeInput in) noexcept {
    std::size_t free_b =
        in.has_nvml_free ? min_size(in.cuda_free_bytes, in.nvml_free_bytes) : in.cuda_free_bytes;
    if (in.is_unified_memory) {
        free_b = min_size(free_b, in.host_effective_avail_bytes);
    }
    const std::size_t steady_floor =
        in.has_explicit_reserve
            ? in.explicit_reserve_bytes
            : (in.is_wddm ? wddm_steady_floor_bytes(in.total_vram_bytes) : k_min_safety_bytes);
    const std::size_t startup_floor =
        in.has_explicit_reserve ? in.explicit_reserve_bytes
                                : max_size(safety_bytes(free_b), steady_floor);
    const std::size_t cap_safety =
        in.has_explicit_reserve ? min_size(in.explicit_reserve_bytes, k_min_safety_bytes)
                                : k_min_safety_bytes;
    const std::size_t eff_budget =
        effective_vram_budget_bytes(in.user_vram_budget_bytes, in.process_used_bytes, cap_safety);
    VramHeadroom out{};
    out.free_bytes = free_b;
    out.steady_floor_bytes = steady_floor;
    out.startup_floor_bytes = startup_floor;
    out.effective_budget_bytes = eff_budget;
    out.usable_startup_bytes = usable_with_floor(free_b, startup_floor, eff_budget);
    out.usable_steady_bytes = usable_with_floor(free_b, steady_floor, eff_budget);
    return out;
}

struct PinBudgetInput {
    std::size_t total_ram_bytes = 0;
    std::size_t available_ram_bytes = 0;
    std::size_t effective_available_ram_bytes = 0;
    std::size_t commit_available_bytes = 0;
    std::size_t pinned_bytes = 0;
    std::size_t pin_limit_bytes = 0;
    std::size_t pin_headroom_bytes = 0;
    bool has_pin_limit_override = false;
    bool is_windows = false;
    bool is_wddm_host = false;
    bool is_unified_memory = false;
    std::size_t platform_pin_budget_bytes = 0;
    bool has_platform_pin_budget = false;
};

struct HostPinBudget {
    std::size_t avail_headroom_bytes = 0;
    std::size_t commit_headroom_bytes = 0;
    std::size_t usable_bytes = 0;
    std::size_t effective_cap_bytes = 0;
};

constexpr std::size_t compute_pin_headroom_bytes(std::size_t total_ram_bytes,
                                                 std::size_t pin_headroom_bytes,
                                                 bool is_wddm_host) noexcept {
    if (total_ram_bytes == 0) return 0;
    const std::size_t k_small_host = static_cast<std::size_t>(4) << 30;
    if (total_ram_bytes < k_small_host) {
        return max_size(pin_headroom_bytes, total_ram_bytes / 4);
    }
    if (is_wddm_host) {
        const std::size_t k_wddm_min = static_cast<std::size_t>(2) << 30;
        const std::size_t k_wddm_max = static_cast<std::size_t>(4) << 30;
        return max_size(pin_headroom_bytes,
                        clamp_size(total_ram_bytes / 8, k_wddm_min, k_wddm_max));
    }
    const std::size_t k_linux_min = static_cast<std::size_t>(1) << 30;
    const std::size_t k_linux_max = static_cast<std::size_t>(2) << 30;
    return max_size(pin_headroom_bytes,
                    clamp_size(total_ram_bytes / 16, k_linux_min, k_linux_max));
}

constexpr HostPinBudget compute_pin_budget(PinBudgetInput in) noexcept {
    HostPinBudget out{};
    if (in.is_unified_memory) return out;
    out.avail_headroom_bytes =
        compute_pin_headroom_bytes(in.total_ram_bytes, in.pin_headroom_bytes, in.is_wddm_host);
    const std::size_t pin_rem = sat_sub(in.pin_limit_bytes, in.pinned_bytes);
    std::size_t cap = 0;
    if (in.is_windows) {
        const std::size_t k_win_commit_cap = static_cast<std::size_t>(4352) << 20;
        out.commit_headroom_bytes = min_size(k_win_commit_cap, in.total_ram_bytes / 4);
        const std::size_t avail_cap = min_size(
            sat_sub(in.available_ram_bytes, out.avail_headroom_bytes),
            sat_sub(in.commit_available_bytes, out.commit_headroom_bytes));
        cap = min_size(avail_cap, pin_rem);
    } else {
        cap = min_size(pin_rem, sat_sub(in.effective_available_ram_bytes, out.avail_headroom_bytes));
    }
    if (!in.has_pin_limit_override && in.has_platform_pin_budget) {
        cap = min_size(cap, in.platform_pin_budget_bytes);
    }
    out.usable_bytes = cap;
    out.effective_cap_bytes = min_size(in.pin_limit_bytes, sat_add(in.pinned_bytes, cap));
    return out;
}

struct KvExtentInput {
    std::size_t pages = 0;
    std::size_t fixed_bytes = 0;
    std::size_t granularity_bytes = 0;
    std::size_t k_stride_bytes = 0;
    std::size_t k_copies = 0;
    std::size_t v_stride_bytes = 0;
    std::size_t v_copies = 0;
    std::size_t aux_stride_bytes = 0;
    std::size_t aux_copies = 0;
    std::size_t index_stride_bytes = 0;
    std::size_t index_copies = 0;
    bool uses_kv_resident = false;
    std::size_t resident_slab_pages = k_kv_resident_slab_pages;
    std::size_t resident_plane_align_bytes = k_kv_resident_plane_align_bytes;
    std::size_t host_page_bytes = 4096;
};

struct KvExtent {
    std::size_t vram_bytes = 0;
    std::size_t host_bytes = 0;
    bool valid = false;
};

constexpr bool add_aligned_plane(std::size_t pages, std::size_t stride_bytes, std::size_t copies,
                                 std::size_t granularity_bytes, std::size_t& total) noexcept {
    if (stride_bytes == 0) return true;
    if (copies == 0 || pages > k_size_max / stride_bytes) return false;
    const std::size_t bytes = pages * stride_bytes;
    const std::size_t rem =
        granularity_bytes > 1
            ? (is_pow2_size(granularity_bytes) ? (bytes & (granularity_bytes - 1))
                                               : (bytes % granularity_bytes))
            : static_cast<std::size_t>(0);
    const std::size_t pad = rem != 0 ? (granularity_bytes - rem) : 0;
    const std::size_t avail = (k_size_max - total) / copies;
    if (bytes > avail || pad > avail - bytes) return false;
    total += (bytes + pad) * copies;
    return true;
}

constexpr KvExtent compute_kv_extent(KvExtentInput in) noexcept {
    KvExtent out{};
    if (!in.uses_kv_resident) {
        std::size_t total = in.fixed_bytes;
        if (!add_aligned_plane(in.pages, in.k_stride_bytes, in.k_copies, in.granularity_bytes,
                               total) ||
            !add_aligned_plane(in.pages, in.v_stride_bytes, in.v_copies, in.granularity_bytes,
                               total) ||
            !add_aligned_plane(in.pages, in.aux_stride_bytes, in.aux_copies, in.granularity_bytes,
                               total) ||
            !add_aligned_plane(in.pages, in.index_stride_bytes, in.index_copies,
                               in.granularity_bytes, total)) {
            return out;
        }
        out.vram_bytes = total;
        out.host_bytes = 0;
        out.valid = true;
        return out;
    }

    std::size_t vram_total = in.fixed_bytes;
    if (!add_aligned_plane(in.pages, in.index_stride_bytes, in.index_copies, in.granularity_bytes,
                           vram_total)) {
        return out;
    }

    const std::size_t slab_pages =
        in.resident_slab_pages > 0 ? in.resident_slab_pages : static_cast<std::size_t>(k_kv_resident_slab_pages);
    const std::size_t align_b =
        in.resident_plane_align_bytes > 0 ? in.resident_plane_align_bytes : k_kv_resident_plane_align_bytes;
    const std::size_t slabs = kv_resident_slab_count(in.pages, slab_pages);

    std::size_t per_slab = 0;
    if (!add_aligned_plane(slab_pages, in.k_stride_bytes, in.k_copies, align_b, per_slab) ||
        !add_aligned_plane(slab_pages, in.v_stride_bytes, in.v_copies, align_b, per_slab) ||
        !add_aligned_plane(slab_pages, in.aux_stride_bytes, in.aux_copies, align_b, per_slab)) {
        return out;
    }
    const std::size_t aligned_slab = align_up_sat(per_slab, align_b);
    if (per_slab > 0 && aligned_slab == k_size_max) return out;
    const std::size_t pinned_slab =
        aligned_slab == 0 ? static_cast<std::size_t>(0)
                          : (in.host_page_bytes > 0
                                 ? align_pin_checked_bytes(aligned_slab, in.host_page_bytes)
                                 : aligned_slab);
    if (aligned_slab > 0 && pinned_slab == 0) return out;
    if (pinned_slab > 0 && slabs > k_size_max / pinned_slab) return out;

    out.vram_bytes = vram_total;
    out.host_bytes = slabs * pinned_slab;
    out.valid = true;
    return out;
}

struct ReconcilePagesInput {
    int planned_reserved_pages = 0;
    int initial_mapped_pages = 1;
    bool is_auto_ctx = false;
    std::size_t free_vram_bytes = 0;
    std::size_t steady_floor_bytes = 0;
    std::size_t cap_bytes = 0;
    bool has_cap = false;
    std::size_t observed_used_bytes = 0;
    std::size_t elastic_reclaimable_bytes = 0;
    std::size_t host_pin_headroom_bytes = 0;
    std::size_t host_ram_headroom_bytes = k_size_max;
    KvExtentInput kv{};
};

constexpr bool reconcile_pages_fits(const ReconcilePagesInput& in, const KvExtent& base_ext,
                                    int pages, std::size_t avail_vram,
                                    std::size_t avail_host) noexcept {
    KvExtentInput probe = in.kv;
    probe.pages = static_cast<std::size_t>(pages);
    const KvExtent next_ext = compute_kv_extent(probe);
    if (!next_ext.valid) return false;
    const std::size_t delta_vram = sat_sub(next_ext.vram_bytes, base_ext.vram_bytes);
    if (delta_vram > avail_vram) return false;
    if (in.kv.uses_kv_resident) {
        const std::size_t delta_host = sat_sub(next_ext.host_bytes, base_ext.host_bytes);
        if (delta_host > avail_host) return false;
    }
    return true;
}

constexpr int reconcile_pages(ReconcilePagesInput in, int max_iters = 31) noexcept {
    const int floor_pages = in.initial_mapped_pages > 1 ? in.initial_mapped_pages : 1;
    if (!in.is_auto_ctx || in.planned_reserved_pages <= floor_pages) {
        return in.planned_reserved_pages;
    }
    std::size_t raw_free = sat_sub(in.free_vram_bytes, in.steady_floor_bytes);
    if (in.has_cap) {
        const std::size_t cap_headroom = sat_sub(in.cap_bytes, in.observed_used_bytes);
        raw_free = min_size(raw_free, cap_headroom);
    }
    const std::size_t avail_vram = sat_add(raw_free, in.elastic_reclaimable_bytes);
    const std::size_t avail_host =
        min_size(in.host_pin_headroom_bytes, in.host_ram_headroom_bytes);

    KvExtentInput base_in = in.kv;
    base_in.pages = static_cast<std::size_t>(floor_pages);
    const KvExtent base_ext = compute_kv_extent(base_in);
    if (!base_ext.valid) return floor_pages;

    if (reconcile_pages_fits(in, base_ext, in.planned_reserved_pages, avail_vram, avail_host)) {
        return in.planned_reserved_pages;
    }
    int lo = floor_pages;
    int hi = in.planned_reserved_pages;
    for (int iter = 0; iter < max_iters; ++iter) {
        if (lo >= hi) break;
        const int mid = lo + (hi - lo + 1) / 2;
        if (reconcile_pages_fits(in, base_ext, mid, avail_vram, avail_host)) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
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

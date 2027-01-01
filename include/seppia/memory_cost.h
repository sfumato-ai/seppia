#pragma once

#include <cstddef>
#include <cstdint>

namespace seppia {
namespace mem {

static constexpr std::size_t k_size_max = static_cast<std::size_t>(-1);
static constexpr std::size_t k_min_safety_bytes = static_cast<std::size_t>(128) << 20;
static constexpr std::size_t k_max_safety_bytes = static_cast<std::size_t>(512) << 20;
static constexpr std::size_t k_win_commit_cap_bytes = static_cast<std::size_t>(4352) << 20;
static constexpr int k_kv_resident_slab_pages = 512;
static constexpr std::size_t k_kv_resident_plane_align_bytes = 256;
static constexpr std::size_t k_kv_resident_transient_stage_budget_bytes =
    static_cast<std::size_t>(64) << 20;
static constexpr int k_kv_grow_steady_tokens = 8192;
static constexpr std::size_t k_direct_elastic_gpu_prefer_pct = 85;
static constexpr int64_t k_int32_max_i64 = static_cast<int64_t>(2147483647);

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
           ((max_pages % slab_pages) != 0 ? static_cast<std::size_t>(1)
                                          : static_cast<std::size_t>(0));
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
    return static_cast<std::size_t>(640) << 20;
}

constexpr std::size_t physical_free_vram_bytes(std::size_t cuda_free_bytes,
                                               std::size_t nvml_free_bytes, bool has_nvml_free,
                                               bool is_wddm, bool is_unified_memory) noexcept {
    if (!has_nvml_free) return cuda_free_bytes;
    if (is_wddm && !is_unified_memory) return nvml_free_bytes;
    return min_size(cuda_free_bytes, nvml_free_bytes);
}

constexpr std::size_t usable_with_floor(std::size_t free_bytes, std::size_t floor_bytes,
                                        std::size_t cap_bytes, std::size_t fixed_bytes = 0,
                                        std::size_t owned_bytes = 0) noexcept {
    const std::size_t physical = sat_sub(free_bytes, floor_bytes);
    const std::size_t remaining = cap_bytes ? sat_sub(cap_bytes, owned_bytes) : physical;
    return sat_sub(min_size(physical, remaining), fixed_bytes);
}

constexpr std::size_t unbacked_growth_bytes(std::size_t target, std::size_t mapped,
                                            std::size_t reclaimable) noexcept {
    return sat_sub(sat_sub(target, mapped), reclaimable);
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

struct PoolGeometry {
    int ctx_tokens = 0;
    int page_tokens = 16;
    int reserved_pages = 0;
    int initial_mapped_pages = 0;
    int floor_pages = 0;
    int tail_pages = 0;
#ifndef __CPROVER__
    constexpr int usable_pages() const noexcept;
    constexpr int64_t reserved_capacity_tokens() const noexcept;
    constexpr int64_t usable_capacity_tokens() const noexcept;
    constexpr int64_t initial_mapped_tokens() const noexcept;
    constexpr bool is_valid() const noexcept;
#endif
};

constexpr int pool_usable_pages(const PoolGeometry& g) noexcept {
    return g.reserved_pages > g.tail_pages && g.tail_pages >= 0 ? (g.reserved_pages - g.tail_pages)
                                                                : 0;
}

constexpr int64_t pool_reserved_capacity_tokens(const PoolGeometry& g) noexcept {
    return g.page_tokens > 0 && g.reserved_pages > 0
               ? static_cast<int64_t>(g.reserved_pages) * static_cast<int64_t>(g.page_tokens)
               : static_cast<int64_t>(0);
}

constexpr int64_t pool_usable_capacity_tokens(const PoolGeometry& g) noexcept {
    const int usable = pool_usable_pages(g);
    return g.page_tokens > 0 && usable > 0
               ? static_cast<int64_t>(usable) * static_cast<int64_t>(g.page_tokens)
               : static_cast<int64_t>(0);
}

constexpr int64_t pool_initial_mapped_tokens(const PoolGeometry& g) noexcept {
    const int64_t phys =
        g.page_tokens > 0 && g.initial_mapped_pages > 0
            ? static_cast<int64_t>(g.initial_mapped_pages) * static_cast<int64_t>(g.page_tokens)
            : static_cast<int64_t>(0);
    return g.ctx_tokens > 0 && static_cast<int64_t>(g.ctx_tokens) < phys
               ? static_cast<int64_t>(g.ctx_tokens)
               : phys;
}

constexpr bool pool_is_valid(const PoolGeometry& g) noexcept {
    if (g.ctx_tokens < 1 || g.page_tokens < 1) return false;
    if (g.tail_pages < 0 || g.reserved_pages <= g.tail_pages) return false;
    if (g.initial_mapped_pages < 1 || g.initial_mapped_pages > g.reserved_pages) return false;
    if (g.floor_pages < 0 || g.floor_pages > g.initial_mapped_pages) return false;
    const int64_t pt64 = static_cast<int64_t>(g.page_tokens);
    const int64_t need_base64 = (static_cast<int64_t>(g.ctx_tokens) + pt64 - 1) / pt64;
    return static_cast<int64_t>(g.reserved_pages) == need_base64 + static_cast<int64_t>(g.tail_pages);
}

#ifndef __CPROVER__
constexpr int PoolGeometry::usable_pages() const noexcept { return pool_usable_pages(*this); }
constexpr int64_t PoolGeometry::reserved_capacity_tokens() const noexcept {
    return pool_reserved_capacity_tokens(*this);
}
constexpr int64_t PoolGeometry::usable_capacity_tokens() const noexcept {
    return pool_usable_capacity_tokens(*this);
}
constexpr int64_t PoolGeometry::initial_mapped_tokens() const noexcept {
    return pool_initial_mapped_tokens(*this);
}
constexpr bool PoolGeometry::is_valid() const noexcept { return pool_is_valid(*this); }
#endif

constexpr bool operator==(const PoolGeometry& a, const PoolGeometry& b) noexcept {
    return a.ctx_tokens == b.ctx_tokens && a.page_tokens == b.page_tokens &&
           a.reserved_pages == b.reserved_pages &&
           a.initial_mapped_pages == b.initial_mapped_pages &&
           a.floor_pages == b.floor_pages && a.tail_pages == b.tail_pages;
}

constexpr bool operator!=(const PoolGeometry& a, const PoolGeometry& b) noexcept {
    return !(a == b);
}

struct PoolGeometryInput {
    int ctx_tokens = 0;
    int page_tokens = 16;
    int floor_tokens = 0;
    int steady_tokens = k_kv_grow_steady_tokens;
    int tail_pages = 0;
    bool is_growing = false;
};

constexpr PoolGeometry make_pool_geometry(PoolGeometryInput in) noexcept {
    PoolGeometry out = {0, 16, 0, 0, 0, 0};
    if (in.ctx_tokens < 1 || in.page_tokens < 1 || in.tail_pages < 0) return out;
    const int64_t pt64 = static_cast<int64_t>(in.page_tokens);
    const int64_t ctx64 = static_cast<int64_t>(in.ctx_tokens);
    const int64_t base_pages64 = (ctx64 + pt64 - 1) / pt64;
    const int64_t reserved64 = base_pages64 + static_cast<int64_t>(in.tail_pages);
    if (reserved64 > k_int32_max_i64) return out;
    const int reserved_pages = static_cast<int>(reserved64);

    int floor_pages = reserved_pages;
    int initial_pages = reserved_pages;
    if (in.is_growing) {
        const int64_t floor_tok64 =
            in.floor_tokens > 0 ? static_cast<int64_t>(in.floor_tokens) : static_cast<int64_t>(1);
        const int64_t clamped_floor_tok64 = floor_tok64 < ctx64 ? floor_tok64 : ctx64;
        const int64_t raw_floor64 = (clamped_floor_tok64 + pt64 - 1) / pt64;
        const int64_t steady_tok64 =
            in.steady_tokens > 0 ? static_cast<int64_t>(in.steady_tokens) : static_cast<int64_t>(1);
        const int64_t want_init_tok64 = floor_tok64 > steady_tok64 ? floor_tok64 : steady_tok64;
        const int64_t clamped_init_tok64 = want_init_tok64 < ctx64 ? want_init_tok64 : ctx64;
        const int64_t raw_init64 = (clamped_init_tok64 + pt64 - 1) / pt64;
        floor_pages = static_cast<int>(raw_floor64 < base_pages64 ? raw_floor64 : base_pages64);
        if (floor_pages < 1) floor_pages = 1;
        initial_pages = static_cast<int>(raw_init64 < base_pages64 ? raw_init64 : base_pages64);
        if (initial_pages < floor_pages) initial_pages = floor_pages;
    }

    out.ctx_tokens = in.ctx_tokens;
    out.page_tokens = in.page_tokens;
    out.reserved_pages = reserved_pages;
    out.initial_mapped_pages = initial_pages;
    out.floor_pages = floor_pages;
    out.tail_pages = in.tail_pages;
    return out;
}

constexpr PoolGeometry retarget_pool_geometry_tail(PoolGeometry base, int new_tail_pages,
                                                   bool grow_initial_with_tail) noexcept {
    if (base.reserved_pages <= 0 || base.tail_pages < 0 || new_tail_pages < 0) return base;
    if (base.reserved_pages <= base.tail_pages) return base;
    const int64_t base_pages64 =
        static_cast<int64_t>(base.reserved_pages) - static_cast<int64_t>(base.tail_pages);
    const int64_t next_reserved64 = base_pages64 + static_cast<int64_t>(new_tail_pages);
    if (next_reserved64 > k_int32_max_i64) {
        PoolGeometry empty = {0, 16, 0, 0, 0, 0};
        return empty;
    }
    PoolGeometry out = base;
    out.tail_pages = new_tail_pages;
    out.reserved_pages = static_cast<int>(next_reserved64);
    if (grow_initial_with_tail) {
        const int64_t base_init64 =
            base.initial_mapped_pages > base.tail_pages
                ? (static_cast<int64_t>(base.initial_mapped_pages) -
                   static_cast<int64_t>(base.tail_pages))
                : static_cast<int64_t>(1);
        const int64_t clamped_base_init64 = base_init64 < base_pages64 ? base_init64 : base_pages64;
        const int64_t next_init64 = clamped_base_init64 + static_cast<int64_t>(new_tail_pages);
        out.initial_mapped_pages = static_cast<int>(
            next_init64 < next_reserved64 ? next_init64 : next_reserved64);
        if (out.floor_pages > out.initial_mapped_pages) {
            out.floor_pages = out.initial_mapped_pages;
        }
    } else if (out.initial_mapped_pages > out.reserved_pages) {
        out.initial_mapped_pages = out.reserved_pages;
        if (out.floor_pages > out.initial_mapped_pages) {
            out.floor_pages = out.initial_mapped_pages;
        }
    }
    return out;
}

constexpr PoolGeometry clamp_pool_geometry_pages(PoolGeometry geom,
                                                 int provable_max_pages) noexcept {
    if (geom.page_tokens < 1 || geom.reserved_pages <= 0 || geom.tail_pages < 0) return geom;
    const int64_t min_from_init =
        geom.initial_mapped_pages > 1 ? static_cast<int64_t>(geom.initial_mapped_pages)
                                      : static_cast<int64_t>(1);
    const int64_t min_from_tail = static_cast<int64_t>(geom.tail_pages) + 1;
    const int64_t min_pages64 = min_from_init > min_from_tail ? min_from_init : min_from_tail;
    if (min_pages64 >= static_cast<int64_t>(geom.reserved_pages)) return geom;
    const int64_t target64 =
        static_cast<int64_t>(provable_max_pages) > min_pages64
            ? static_cast<int64_t>(provable_max_pages)
            : min_pages64;
    if (target64 >= static_cast<int64_t>(geom.reserved_pages)) return geom;
    const int clamped_pages = static_cast<int>(target64);
    const int64_t usable_pages64 = target64 - static_cast<int64_t>(geom.tail_pages);
    const int64_t usable_ctx64 = usable_pages64 * static_cast<int64_t>(geom.page_tokens);
    const int64_t bounded_ctx64 = usable_ctx64 < k_int32_max_i64 ? usable_ctx64 : k_int32_max_i64;
    const int new_ctx =
        (geom.ctx_tokens > 0 && static_cast<int64_t>(geom.ctx_tokens) < bounded_ctx64)
            ? geom.ctx_tokens
            : static_cast<int>(bounded_ctx64);
    geom.reserved_pages = clamped_pages;
    geom.ctx_tokens = new_ctx;
    if (geom.floor_pages > geom.initial_mapped_pages) {
        geom.floor_pages = geom.initial_mapped_pages;
    }
    return geom;
}

struct DeviceCapacityInput {
    std::size_t cuda_free_bytes = 0;
    std::size_t nvml_free_bytes = 0;
    bool has_nvml_free = false;
    std::size_t total_bytes = 0;
    std::size_t owned_bytes = 0;
    std::size_t nvml_process_usage_bytes = 0;
    bool has_nvml_process_usage = false;
    std::size_t external_baseline_used_bytes = 0;
    bool has_external_baseline = false;
    std::size_t graph_pool_reserved_bytes = 0;
    std::size_t default_mempool_reserved_bytes = 0;
    bool is_wddm = false;
    bool is_unified_memory = false;
    std::size_t host_total_ram_bytes = 0;
};

struct DeviceCapacity {
    std::size_t free_bytes = 0;
    std::size_t cap_bytes = 0;
    std::size_t used_bytes = 0;
    std::size_t accounted_used_bytes = 0;
};

constexpr DeviceCapacity observe_device_capacity(DeviceCapacityInput in) noexcept {
    const std::size_t reported_free = physical_free_vram_bytes(
        in.cuda_free_bytes, in.nvml_free_bytes, in.has_nvml_free, in.is_wddm,
        in.is_unified_memory);
    const std::size_t pool_reserved =
        sat_add(in.graph_pool_reserved_bytes, in.default_mempool_reserved_bytes);
    const std::size_t owned_plus_pools = sat_add(in.owned_bytes, pool_reserved);
    const std::size_t device_used = sat_sub(in.total_bytes, reported_free);
    const std::size_t fallback_used =
        (!in.is_unified_memory && in.has_external_baseline)
            ? sat_sub(device_used, in.external_baseline_used_bytes)
            : owned_plus_pools;
    const std::size_t telemetry_used =
        in.has_nvml_process_usage ? max_size(in.nvml_process_usage_bytes, owned_plus_pools)
                                  : max_size(fallback_used, owned_plus_pools);
    const std::size_t cap =
        (in.is_unified_memory && in.host_total_ram_bytes > 0)
            ? min_size(in.total_bytes, in.host_total_ram_bytes)
            : in.total_bytes;
    const std::size_t cap_used =
        in.has_nvml_process_usage
            ? max_size(in.owned_bytes, in.nvml_process_usage_bytes)
            : ((!in.is_unified_memory && in.has_external_baseline)
                   ? max_size(in.owned_bytes, fallback_used)
                   : in.owned_bytes);
    const std::size_t remaining = sat_sub(cap, cap_used);
    DeviceCapacity out{};
    out.free_bytes = min_size(reported_free, remaining);
    out.cap_bytes = cap;
    out.used_bytes = telemetry_used;
    out.accounted_used_bytes = cap_used;
    return out;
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

constexpr VramHeadroom plan_headroom(VramProbeInput in) noexcept {
    std::size_t free_b = physical_free_vram_bytes(in.cuda_free_bytes, in.nvml_free_bytes,
                                                  in.has_nvml_free, in.is_wddm,
                                                  in.is_unified_memory);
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

constexpr std::size_t pin_headroom_bytes(std::size_t total_ram_bytes,
                                         std::size_t min_headroom_bytes,
                                         bool is_wddm_host) noexcept {
    if (total_ram_bytes == 0) return 0;
    const std::size_t k_small_host = static_cast<std::size_t>(4) << 30;
    if (total_ram_bytes < k_small_host) {
        return max_size(min_headroom_bytes, total_ram_bytes / 4);
    }
    if (is_wddm_host) {
        const std::size_t k_wddm_min = static_cast<std::size_t>(2) << 30;
        const std::size_t k_wddm_max = static_cast<std::size_t>(4) << 30;
        return max_size(min_headroom_bytes,
                        clamp_size(total_ram_bytes / 8, k_wddm_min, k_wddm_max));
    }
    const std::size_t k_linux_min = static_cast<std::size_t>(1) << 30;
    const std::size_t k_linux_max = static_cast<std::size_t>(2) << 30;
    return max_size(min_headroom_bytes,
                    clamp_size(total_ram_bytes / 16, k_linux_min, k_linux_max));
}

constexpr HostPinBudget compute_pin_budget(PinBudgetInput in) noexcept {
    HostPinBudget out{};
    if (in.is_unified_memory) return out;
    out.avail_headroom_bytes =
        pin_headroom_bytes(in.total_ram_bytes, in.pin_headroom_bytes, in.is_wddm_host);
    const std::size_t pin_rem = sat_sub(in.pin_limit_bytes, in.pinned_bytes);
    std::size_t cap = 0;
    if (in.is_windows) {
        out.commit_headroom_bytes = min_size(k_win_commit_cap_bytes, in.total_ram_bytes / 4);
        const std::size_t avail_cap =
            min_size(sat_sub(in.available_ram_bytes, out.avail_headroom_bytes),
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

struct Budget {
    std::size_t vram_free_bytes = 0;
    std::size_t vram_floor_bytes = 0;
    std::size_t vram_cap_bytes = 0;
    std::size_t vram_owned_bytes = 0;
    std::size_t host_ram_free_bytes = 0;
    std::size_t host_commit_free_bytes = 0;
    std::size_t host_pin_free_bytes = 0;
#ifndef __CPROVER__
    constexpr std::size_t vram_usable_bytes(std::size_t fixed_bytes = 0) const noexcept;
    constexpr std::size_t host_pin_usable_bytes(std::size_t used_pin_bytes = 0,
                                                std::size_t used_ram_bytes = 0) const noexcept;
#endif
};

constexpr std::size_t budget_vram_usable_bytes(const Budget& b,
                                               std::size_t fixed_bytes = 0) noexcept {
    return usable_with_floor(b.vram_free_bytes, b.vram_floor_bytes, b.vram_cap_bytes, fixed_bytes,
                             b.vram_owned_bytes);
}

constexpr std::size_t budget_host_pin_usable_bytes(const Budget& b, std::size_t used_pin_bytes = 0,
                                                   std::size_t used_ram_bytes = 0) noexcept {
    const std::size_t pin_rem = sat_sub(b.host_pin_free_bytes, used_pin_bytes);
    const std::size_t ram_rem = sat_sub(b.host_ram_free_bytes, used_ram_bytes);
    const std::size_t commit_rem = sat_sub(b.host_commit_free_bytes, used_ram_bytes);
    return min_size(pin_rem, min_size(ram_rem, commit_rem));
}

#ifndef __CPROVER__
constexpr std::size_t Budget::vram_usable_bytes(std::size_t fixed_bytes) const noexcept {
    return budget_vram_usable_bytes(*this, fixed_bytes);
}

constexpr std::size_t Budget::host_pin_usable_bytes(std::size_t used_pin_bytes,
                                                    std::size_t used_ram_bytes) const noexcept {
    return budget_host_pin_usable_bytes(*this, used_pin_bytes, used_ram_bytes);
}
#endif

struct HostLoadCost {
    std::size_t pinned_aux_bytes = 0;
    std::size_t ple_host_aligned_bytes = 0;
    bool is_ple_pinned = false;
    std::size_t load_pin_bytes = 0;
    std::size_t load_ram_bytes = 0;
};

constexpr HostLoadCost host_load_cost(std::size_t effective_aux_pin_bytes,
                                      std::size_t embed_host_pin_bytes,
                                      std::size_t draft_pin_bytes,
                                      std::size_t expert_host_bytes,
                                      std::size_t expert_pinned_stage_bytes,
                                      std::size_t ple_host_aligned_bytes,
                                      bool is_ple_pinned) noexcept {
    HostLoadCost out{};
    std::size_t aux = sat_add(effective_aux_pin_bytes, embed_host_pin_bytes);
    aux = sat_add(aux, draft_pin_bytes);
    aux = sat_add(aux, expert_host_bytes);
    aux = sat_add(aux, expert_pinned_stage_bytes);
    out.pinned_aux_bytes = aux;
    out.ple_host_aligned_bytes = ple_host_aligned_bytes;
    out.is_ple_pinned = is_ple_pinned;
    out.load_pin_bytes =
        sat_add(aux, is_ple_pinned ? ple_host_aligned_bytes : static_cast<std::size_t>(0));
    out.load_ram_bytes = sat_add(aux, ple_host_aligned_bytes);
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
    std::size_t resident_pages = 0;
    std::size_t page_tokens = 16;
    std::size_t max_selected_blocks_per_row = 0;
    std::size_t sparse_block_tokens = 1;
    std::size_t max_step_rows = 1;
    std::size_t prefill_chunk_tokens = 1;
};

struct KvExtent {
    std::size_t vram_bytes = 0;
    std::size_t host_bytes = 0;
    bool valid = false;
};

constexpr std::size_t kv_stage_planes_bytes(std::size_t pages, std::size_t k_stride,
                                            std::size_t v_stride, std::size_t aux_stride,
                                            std::size_t align_bytes) noexcept {
    std::size_t total = 0;
    if (k_stride > 0) total = sat_add(total, align_up_sat(sat_mul(pages, k_stride), align_bytes));
    if (v_stride > 0) total = sat_add(total, align_up_sat(sat_mul(pages, v_stride), align_bytes));
    if (aux_stride > 0) {
        total = sat_add(total, align_up_sat(sat_mul(pages, aux_stride), align_bytes));
    }
    return total;
}

constexpr std::size_t kv_resident_metadata_vram_bytes(const KvExtentInput& in,
                                                      std::size_t reserved_pages) noexcept {
    const std::size_t layers = max_size(in.k_copies, in.v_copies);
    const std::size_t align_b =
        in.resident_plane_align_bytes > 0 ? in.resident_plane_align_bytes
                                          : k_kv_resident_plane_align_bytes;
    const std::size_t slab_p =
        in.resident_slab_pages > 0 ? in.resident_slab_pages
                                   : static_cast<std::size_t>(k_kv_resident_slab_pages);
    const std::size_t pt = in.page_tokens > 0 ? in.page_tokens : static_cast<std::size_t>(1);
    const std::size_t res_pages =
        in.resident_pages > 0 ? in.resident_pages : static_cast<std::size_t>(1);
    const std::size_t step_rows =
        in.max_step_rows > 0 ? in.max_step_rows : static_cast<std::size_t>(1);
    const std::size_t pages_per_row = sat_add(in.max_selected_blocks_per_row, 2);
    const std::size_t max_misses =
        min_size(res_pages, max_size(static_cast<std::size_t>(1024), sat_mul(step_rows, pages_per_row)));
    const std::size_t used_words = kv_resident_slab_count(res_pages, 32);

    std::size_t per_layer = align_up_sat(sat_mul(reserved_pages, sizeof(int32_t)), align_b);
    per_layer = sat_add(per_layer, align_up_sat(sat_mul(res_pages, sizeof(int32_t)), align_b));
    per_layer = sat_add(per_layer, align_up_sat(sat_mul(used_words, sizeof(uint32_t)), align_b));
    per_layer = sat_add(per_layer, align_up_sat(sat_mul(res_pages, sizeof(uint32_t)), align_b));
    per_layer =
        sat_add(per_layer, align_up_sat(sat_mul(sat_mul(2, max_misses), sizeof(int32_t)), align_b));
    per_layer = sat_add(per_layer, align_b);

    const std::size_t total_slabs =
        max_size(static_cast<std::size_t>(1),
                 kv_resident_slab_count(max_size(static_cast<std::size_t>(1), reserved_pages),
                                        slab_p));
    const std::size_t d_chunks_bytes =
        align_up_sat(sat_mul(total_slabs, sizeof(uint64_t)), align_b);

    const std::size_t sparse_blk =
        in.sparse_block_tokens > 0 ? in.sparse_block_tokens : static_cast<std::size_t>(1);
    const std::size_t sparse_budget_tokens =
        sat_mul(in.max_selected_blocks_per_row, sparse_blk);
    const std::size_t prefill_toks =
        in.prefill_chunk_tokens > 0 ? in.prefill_chunk_tokens : static_cast<std::size_t>(1);
    const std::size_t stage_prefill = sat_add(kv_resident_slab_count(prefill_toks, pt), 2);
    const std::size_t stage_sparse =
        sat_add(kv_resident_slab_count(max_size(static_cast<std::size_t>(1), sparse_budget_tokens),
                                       pt),
                2);
    const std::size_t stage_pages = max_size(stage_prefill, stage_sparse);
    const std::size_t single_stage_bytes =
        kv_stage_planes_bytes(stage_pages, in.k_stride_bytes, in.v_stride_bytes,
                              in.aux_stride_bytes, align_b);
    const std::size_t per_page_bytes =
        sat_add(sat_add(in.k_stride_bytes, in.v_stride_bytes), in.aux_stride_bytes);

    std::size_t transient_stage_bytes = 0;
    const std::size_t transient_pad = sat_mul(3, align_b);
    if (per_page_bytes > 0 && k_kv_resident_transient_stage_budget_bytes > transient_pad) {
        const std::size_t budget_pages =
            (k_kv_resident_transient_stage_budget_bytes - transient_pad) / per_page_bytes;
        const std::size_t cap_pages = min_size(budget_pages, reserved_pages);
        if (cap_pages > 0) {
            transient_stage_bytes = kv_stage_planes_bytes(
                cap_pages, in.k_stride_bytes, in.v_stride_bytes, in.aux_stride_bytes, align_b);
        }
    }

    std::size_t total = sat_mul(layers, per_layer);
    total = sat_add(total, d_chunks_bytes);
    total = sat_add(total, sat_mul(2, single_stage_bytes));
    total = sat_add(total, transient_stage_bytes);
    return total;
}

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

constexpr std::size_t kv_resident_slab_pin_bytes(const KvExtentInput& in, bool& valid_out) noexcept {
    const std::size_t slab_pages =
        in.resident_slab_pages > 0 ? in.resident_slab_pages
                                   : static_cast<std::size_t>(k_kv_resident_slab_pages);
    const std::size_t align_b =
        in.resident_plane_align_bytes > 0 ? in.resident_plane_align_bytes
                                          : k_kv_resident_plane_align_bytes;
    std::size_t per_slab = 0;
    if (!add_aligned_plane(slab_pages, in.k_stride_bytes, in.k_copies, align_b, per_slab) ||
        !add_aligned_plane(slab_pages, in.v_stride_bytes, in.v_copies, align_b, per_slab) ||
        !add_aligned_plane(slab_pages, in.aux_stride_bytes, in.aux_copies, align_b, per_slab)) {
        valid_out = false;
        return 0;
    }
    const std::size_t aligned_slab = align_up_sat(per_slab, align_b);
    if (per_slab > 0 && aligned_slab == k_size_max) {
        valid_out = false;
        return 0;
    }
    const std::size_t pinned_slab =
        aligned_slab == 0 ? static_cast<std::size_t>(0)
                          : (in.host_page_bytes > 0
                                 ? align_pin_checked_bytes(aligned_slab, in.host_page_bytes)
                                 : aligned_slab);
    if (aligned_slab > 0 && pinned_slab == 0) {
        valid_out = false;
        return 0;
    }
    valid_out = true;
    return pinned_slab;
}

constexpr KvExtent kv_extent(KvExtentInput in) noexcept {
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
    if (in.resident_pages > 0) {
        const std::size_t meta_bytes = kv_resident_metadata_vram_bytes(in, in.pages);
        if (meta_bytes > k_size_max - vram_total) return out;
        vram_total += meta_bytes;
    }

    const std::size_t slab_pages =
        in.resident_slab_pages > 0 ? in.resident_slab_pages
                                   : static_cast<std::size_t>(k_kv_resident_slab_pages);
    const std::size_t slabs = kv_resident_slab_count(in.pages, slab_pages);
    bool slab_ok = false;
    const std::size_t pinned_slab = kv_resident_slab_pin_bytes(in, slab_ok);
    if (!slab_ok) return out;
    if (pinned_slab > 0 && slabs > k_size_max / pinned_slab) return out;

    out.vram_bytes = vram_total;
    out.host_bytes = slabs * pinned_slab;
    out.valid = true;
    return out;
}

struct KvBytes {
    std::size_t initial_vram_bytes = 0;
    std::size_t grow_vram_bytes = 0;
    std::size_t reserved_vram_bytes = 0;
    std::size_t initial_host_bytes = 0;
    std::size_t grow_host_bytes = 0;
    std::size_t reserved_host_bytes = 0;
    bool valid = false;
};

constexpr KvBytes kv_phase_bytes(KvExtentInput in, std::size_t reserved_pages,
                                 std::size_t initial_mapped_pages) noexcept {
    KvBytes out{};
    if (initial_mapped_pages > reserved_pages) return out;
    if (!in.uses_kv_resident) {
        KvExtentInput init_in = in;
        init_in.pages = initial_mapped_pages;
        KvExtentInput res_in = in;
        res_in.pages = reserved_pages;
        const KvExtent init_ext = kv_extent(init_in);
        const KvExtent res_ext = kv_extent(res_in);
        if (!init_ext.valid || !res_ext.valid || res_ext.vram_bytes < init_ext.vram_bytes) {
            return out;
        }
        out.initial_vram_bytes = init_ext.vram_bytes;
        out.grow_vram_bytes = res_ext.vram_bytes - init_ext.vram_bytes;
        out.reserved_vram_bytes = res_ext.vram_bytes;
        out.valid = true;
        return out;
    }

    std::size_t pool_vram = in.fixed_bytes;
    if (!add_aligned_plane(in.resident_pages, in.k_stride_bytes, in.k_copies, in.granularity_bytes,
                           pool_vram) ||
        !add_aligned_plane(in.resident_pages, in.v_stride_bytes, in.v_copies, in.granularity_bytes,
                           pool_vram) ||
        !add_aligned_plane(in.resident_pages, in.aux_stride_bytes, in.aux_copies,
                           in.granularity_bytes, pool_vram)) {
        return out;
    }
    std::size_t init_index = 0;
    std::size_t res_index = 0;
    if (!add_aligned_plane(initial_mapped_pages, in.index_stride_bytes, in.index_copies,
                           in.granularity_bytes, init_index) ||
        !add_aligned_plane(reserved_pages, in.index_stride_bytes, in.index_copies,
                           in.granularity_bytes, res_index) ||
        res_index < init_index) {
        return out;
    }
    const std::size_t meta_vram =
        in.resident_pages > 0 ? kv_resident_metadata_vram_bytes(in, reserved_pages)
                              : static_cast<std::size_t>(0);
    if (init_index > k_size_max - pool_vram) return out;
    const std::size_t pool_plus_init = pool_vram + init_index;
    if (meta_vram > k_size_max - pool_plus_init) return out;
    const std::size_t initial_vram = pool_plus_init + meta_vram;
    const std::size_t grow_vram = res_index - init_index;
    if (grow_vram > k_size_max - initial_vram) return out;

    const std::size_t slab_pages =
        in.resident_slab_pages > 0 ? in.resident_slab_pages
                                   : static_cast<std::size_t>(k_kv_resident_slab_pages);
    const std::size_t total_slabs =
        max_size(static_cast<std::size_t>(1),
                 kv_resident_slab_count(max_size(static_cast<std::size_t>(1), reserved_pages),
                                        slab_pages));
    const std::size_t init_slabs = min_size(
        total_slabs,
        max_size(static_cast<std::size_t>(1),
                 kv_resident_slab_count(max_size(static_cast<std::size_t>(1), initial_mapped_pages),
                                        slab_pages)));
    bool slab_ok = false;
    const std::size_t pinned_slab = kv_resident_slab_pin_bytes(in, slab_ok);
    if (!slab_ok) return out;
    if (pinned_slab > 0 && total_slabs > k_size_max / pinned_slab) return out;

    out.initial_vram_bytes = initial_vram;
    out.grow_vram_bytes = grow_vram;
    out.reserved_vram_bytes = initial_vram + grow_vram;
    out.initial_host_bytes = init_slabs * pinned_slab;
    out.grow_host_bytes = (total_slabs - init_slabs) * pinned_slab;
    out.reserved_host_bytes = total_slabs * pinned_slab;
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

constexpr bool reconcile_pages_fits(const ReconcilePagesInput& in, int floor_pages, int pages,
                                    std::size_t avail_vram, std::size_t avail_host) noexcept {
    if (pages <= floor_pages) return true;
    const KvBytes phase = kv_phase_bytes(in.kv, static_cast<std::size_t>(pages),
                                         static_cast<std::size_t>(floor_pages));
    if (!phase.valid) return false;
    if (phase.grow_vram_bytes > avail_vram) return false;
    if (in.kv.uses_kv_resident && phase.grow_host_bytes > avail_host) return false;
    return true;
}

constexpr std::size_t reconcile_avail_vram_bytes(const ReconcilePagesInput& in) noexcept {
    std::size_t avail_vram =
        in.free_vram_bytes >= in.steady_floor_bytes
            ? sat_add(in.free_vram_bytes - in.steady_floor_bytes, in.elastic_reclaimable_bytes)
            : sat_sub(in.elastic_reclaimable_bytes, in.steady_floor_bytes - in.free_vram_bytes);
    if (in.has_cap) {
        const std::size_t cap_avail =
            in.cap_bytes >= in.observed_used_bytes
                ? sat_add(in.cap_bytes - in.observed_used_bytes, in.elastic_reclaimable_bytes)
                : sat_sub(in.elastic_reclaimable_bytes, in.observed_used_bytes - in.cap_bytes);
        avail_vram = min_size(avail_vram, cap_avail);
    }
    return avail_vram;
}

constexpr int reconcile_pages(ReconcilePagesInput in, int max_iters = 31) noexcept {
    const int floor_pages = in.initial_mapped_pages > 1 ? in.initial_mapped_pages : 1;
    if (!in.is_auto_ctx || in.planned_reserved_pages <= floor_pages) {
        return in.planned_reserved_pages;
    }
    const std::size_t avail_vram = reconcile_avail_vram_bytes(in);
    const std::size_t avail_host =
        min_size(in.host_pin_headroom_bytes, in.host_ram_headroom_bytes);

    if (reconcile_pages_fits(in, floor_pages, in.planned_reserved_pages, avail_vram, avail_host)) {
        return in.planned_reserved_pages;
    }
    int lo = floor_pages;
    int hi = in.planned_reserved_pages;
    for (int iter = 0; iter < max_iters; ++iter) {
        if (lo >= hi) break;
        const int mid = lo + (hi - lo + 1) / 2;
        if (reconcile_pages_fits(in, floor_pages, mid, avail_vram, avail_host)) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

constexpr std::size_t effective_tier_order(std::size_t base_tier_order,
                                           bool is_auto_direct_elastic_gpu,
                                           std::size_t resident_experts,
                                           std::size_t total_moe_experts) noexcept {
    if (is_auto_direct_elastic_gpu && base_tier_order > static_cast<std::size_t>(1) &&
        total_moe_experts > 0 &&
        sat_mul(resident_experts, static_cast<std::size_t>(100)) >=
            sat_mul(total_moe_experts, k_direct_elastic_gpu_prefer_pct)) {
        return static_cast<std::size_t>(1);
    }
    return base_tier_order;
}

struct ChoiceRank {
    int ctx_tokens = 0;
    std::size_t profile_order = 0;
    int protected_work[7] = {0, 0, 0, 0, 0, 0, 0};
    bool uses_kv_resident = false;
    bool is_fully_resident = false;
    std::size_t tier_order = 0;
    bool has_pinned_host_table = false;
    bool allows_direct_dispatch = true;
    bool has_compact_drafter = false;
    bool has_vram_codebooks = false;
    int prefill_chunk_tokens = 0;
    std::size_t working_set_order = 0;
    std::size_t resident_experts = 0;
    int min_cached_slots = 0;
    std::size_t vision_order = 0;
    int active_slots = 1;
    std::size_t upgrade_order = 0;
    int checkpoint_slots = 0;
};

constexpr int compare_choice_rank(const ChoiceRank& a, const ChoiceRank& b) noexcept {
    if (a.ctx_tokens != b.ctx_tokens) return a.ctx_tokens > b.ctx_tokens ? 1 : -1;
    if (a.profile_order != b.profile_order) return a.profile_order < b.profile_order ? 1 : -1;
    if (a.uses_kv_resident != b.uses_kv_resident) return !a.uses_kv_resident ? 1 : -1;
    if (a.is_fully_resident != b.is_fully_resident) return a.is_fully_resident ? 1 : -1;
    for (int i = 0; i < 7; ++i) {
        if (a.protected_work[i] != b.protected_work[i]) {
            return a.protected_work[i] > b.protected_work[i] ? 1 : -1;
        }
    }
    if (a.tier_order != b.tier_order) return a.tier_order < b.tier_order ? 1 : -1;
    if (a.has_pinned_host_table != b.has_pinned_host_table) {
        return a.has_pinned_host_table ? 1 : -1;
    }
    if (a.allows_direct_dispatch != b.allows_direct_dispatch) {
        return a.allows_direct_dispatch ? 1 : -1;
    }
    if (a.has_compact_drafter != b.has_compact_drafter) {
        return a.has_compact_drafter ? 1 : -1;
    }
    if (a.has_vram_codebooks != b.has_vram_codebooks) {
        return a.has_vram_codebooks ? 1 : -1;
    }
    if (a.prefill_chunk_tokens != b.prefill_chunk_tokens) {
        return a.prefill_chunk_tokens > b.prefill_chunk_tokens ? 1 : -1;
    }
    if (a.working_set_order != b.working_set_order) {
        return a.working_set_order < b.working_set_order ? 1 : -1;
    }
    if (a.resident_experts != b.resident_experts) {
        return a.resident_experts > b.resident_experts ? 1 : -1;
    }
    if (a.min_cached_slots != b.min_cached_slots) {
        return a.min_cached_slots > b.min_cached_slots ? 1 : -1;
    }
    if (a.vision_order != b.vision_order) return a.vision_order < b.vision_order ? 1 : -1;
    if (a.active_slots != b.active_slots) return a.active_slots > b.active_slots ? 1 : -1;
    if (a.upgrade_order != b.upgrade_order) return a.upgrade_order < b.upgrade_order ? 1 : -1;
    if (a.checkpoint_slots != b.checkpoint_slots) {
        return a.checkpoint_slots > b.checkpoint_slots ? 1 : -1;
    }
    return 0;
}

struct ChoiceUpperBound {
    int max_ctx_tokens = 0;
    std::size_t min_profile_order = 0;
    bool can_beat_protected_work = true;
    bool must_use_kv_resident = false;
    bool can_be_fully_resident = true;
    std::size_t min_tier_order = 0;
    bool can_promote_direct_elastic_gpu = false;
    bool can_have_pinned_host_table = true;
    bool can_allow_direct_dispatch = true;
    bool can_have_compact_drafter = true;
    bool can_have_vram_codebooks = true;
    int max_prefill_chunk_tokens = 2147483647;
    std::size_t min_working_set_order = 0;
    std::size_t max_resident_experts = k_size_max;
    int max_min_cached_slots = 2147483647;
    std::size_t min_vision_order = 0;
    int max_active_slots = 2147483647;
    std::size_t min_upgrade_order = 0;
    int max_checkpoint_slots = 2147483647;
#ifndef __CPROVER__
    constexpr std::size_t effective_min_tier_order() const noexcept;
#endif
};

constexpr std::size_t choice_effective_min_tier_order(const ChoiceUpperBound& ub) noexcept {
    return ub.can_promote_direct_elastic_gpu && ub.min_tier_order > static_cast<std::size_t>(1)
               ? static_cast<std::size_t>(1)
               : ub.min_tier_order;
}

#ifndef __CPROVER__
constexpr std::size_t ChoiceUpperBound::effective_min_tier_order() const noexcept {
    return choice_effective_min_tier_order(*this);
}
#endif

constexpr bool can_outrank(const ChoiceUpperBound& ub, const ChoiceRank& winner) noexcept {
    if (ub.max_ctx_tokens != winner.ctx_tokens) return ub.max_ctx_tokens > winner.ctx_tokens;
    if (ub.min_profile_order != winner.profile_order) {
        return ub.min_profile_order < winner.profile_order;
    }
    if (ub.must_use_kv_resident != winner.uses_kv_resident) return !ub.must_use_kv_resident;
    if (ub.can_be_fully_resident != winner.is_fully_resident) return ub.can_be_fully_resident;
    if (ub.can_beat_protected_work) return true;
    const std::size_t eff_tier = choice_effective_min_tier_order(ub);
    if (eff_tier != winner.tier_order) return eff_tier < winner.tier_order;
    if (ub.can_have_pinned_host_table != winner.has_pinned_host_table) {
        return ub.can_have_pinned_host_table;
    }
    if (ub.can_allow_direct_dispatch != winner.allows_direct_dispatch) {
        return ub.can_allow_direct_dispatch;
    }
    if (ub.can_have_compact_drafter != winner.has_compact_drafter) {
        return ub.can_have_compact_drafter;
    }
    if (ub.can_have_vram_codebooks != winner.has_vram_codebooks) {
        return ub.can_have_vram_codebooks;
    }
    if (ub.max_prefill_chunk_tokens != winner.prefill_chunk_tokens) {
        return ub.max_prefill_chunk_tokens > winner.prefill_chunk_tokens;
    }
    if (ub.min_working_set_order != winner.working_set_order) {
        return ub.min_working_set_order < winner.working_set_order;
    }
    if (ub.max_resident_experts != winner.resident_experts) {
        return ub.max_resident_experts > winner.resident_experts;
    }
    if (ub.max_min_cached_slots != winner.min_cached_slots) {
        return ub.max_min_cached_slots > winner.min_cached_slots;
    }
    if (ub.min_vision_order != winner.vision_order) return ub.min_vision_order < winner.vision_order;
    if (ub.max_active_slots != winner.active_slots) {
        return ub.max_active_slots > winner.active_slots;
    }
    if (ub.min_upgrade_order != winner.upgrade_order) {
        return ub.min_upgrade_order < winner.upgrade_order;
    }
    if (ub.max_checkpoint_slots != winner.checkpoint_slots) {
        return ub.max_checkpoint_slots > winner.checkpoint_slots;
    }
    return true;
}

}  // namespace mem
}  // namespace seppia

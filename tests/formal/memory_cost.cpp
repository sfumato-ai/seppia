#include "seppia/mem.h"

typedef unsigned __int128 Wide;

int main() {
    static_assert(sizeof(std::size_t) == 8, "requires a 64-bit target");
    static_assert(sizeof(Wide) == 16, "requires a 128-bit reference");
    std::size_t a, b, c, d, e;
    __CPROVER_havoc_object(&a);
    __CPROVER_havoc_object(&b);
    __CPROVER_havoc_object(&c);
    __CPROVER_havoc_object(&d);
    __CPROVER_havoc_object(&e);
    const Wide zero = 0;
    const Wide max_size = static_cast<std::size_t>(-1);
    const Wide sum = static_cast<Wide>(a) + b;

    __CPROVER_assert(seppia::mem::sat_add(a, b) == (sum > max_size ? max_size : sum),
                     "sum saturates only on overflow");
    __CPROVER_assert(seppia::mem::sat_sub(a, b) == (a >= b ? a - b : static_cast<std::size_t>(0)),
                     "subtraction cannot wrap");
    const Wide steady = static_cast<Wide>(b) + c;
    const Wide peak = steady > a ? steady : static_cast<Wide>(a);
    __CPROVER_assert(seppia::mem::phase_peak(a, b, c) == (peak > max_size ? max_size : peak),
                     "exclusive phases take exactly their maximum simultaneous allocation");
    __CPROVER_assert(seppia::mem::fits(e, 0, 0, 0, 0), "empty allocation always fits");
    const bool tail_fits = a <= e && seppia::mem::fits(e - a, b, c, d, 0);
    __CPROVER_assert(seppia::mem::fits(e, a, b, c, d) == tail_fits,
                     "admission is equivalent to removing one affordable charge");
    __CPROVER_assert((a <= e && b <= e - a) == (sum <= e),
                     "one affordable charge preserves exact remaining capacity");
    const Wide usable = seppia::mem::usable_with_floor(a, b, c, d);
    const Wide cost = static_cast<Wide>(e) + d;
    const bool admissible = cost + b <= a && (c == 0 || cost <= c);
    __CPROVER_assert(e == 0 || (e <= usable) == admissible,
                     "floor and budget cap admit exactly the positive affordable requests");
    const Wide after_owned = seppia::mem::usable_with_floor(a, b, c, 0, d);
    const bool admissible_owned = static_cast<Wide>(e) + b <= a && (c == 0 || cost <= c);
    __CPROVER_assert(e == 0 || (e <= after_owned) == admissible_owned,
                     "owned bytes constrain only the cap and never increase physical free");
    const std::size_t deficit = seppia::mem::unbacked_growth_bytes(a, b, c);
    const Wide covered = static_cast<Wide>(b) + c;
    const Wide due = covered < a ? static_cast<Wide>(a) - covered : zero;
    __CPROVER_assert(deficit == due, "growth charges exactly the uncovered mapped extent");
    __CPROVER_assert((deficit <= d) == (a <= covered + d),
                     "growth fits exactly when mapped plus reclaimed plus free covers the target");
    __CPROVER_assert(deficit == 0 || covered + deficit - 1 < a,
                     "one byte below the growth charge cannot satisfy the target");

    const std::size_t mul_scale = static_cast<std::size_t>(1) << (b & static_cast<std::size_t>(15));
    const Wide prod = static_cast<Wide>(a) * mul_scale;
    __CPROVER_assert(seppia::mem::sat_mul(a, mul_scale) == (prod > max_size ? max_size : prod) &&
                         seppia::mem::sat_mul(a, 0) == 0 && seppia::mem::sat_mul(0, a) == 0,
                     "product saturates only on 64-bit overflow");
    const std::size_t align = static_cast<std::size_t>(256);
    const std::size_t aligned = seppia::mem::align_up_sat(a, align);
    __CPROVER_assert(aligned >= a && (aligned == seppia::mem::k_size_max || (aligned % align) == 0),
                     "align_up_sat never wraps and aligns whenever unsaturated");
    __CPROVER_assert(!seppia::mem::has_ram_headroom_bytes(0, b, c, d),
                     "has_ram_headroom_bytes fails closed when total_bytes is zero");
    const bool headroom_ok = (a > 0) && (c > 0) && (static_cast<Wide>(c) + d <= b);
    __CPROVER_assert(seppia::mem::has_ram_headroom_bytes(a, b, c, d) == headroom_ok,
                     "has_ram_headroom_bytes admits exactly positive requests leaving headroom");
    __CPROVER_assert(a > b || seppia::mem::usable_with_floor(a, c, d, e, 0) <=
                                  seppia::mem::usable_with_floor(b, c, d, e, 0),
                     "usable_with_floor is monotonically non-decreasing in free_bytes");
    __CPROVER_assert(c > d || seppia::mem::unbacked_growth_bytes(a, b, d) <=
                                  seppia::mem::unbacked_growth_bytes(a, b, c),
                     "unbacked_growth_bytes is monotonically non-increasing in reclaimable");
    const std::size_t reclaim_need = seppia::mem::vram_reclaim_deficit_bytes(a, b);
    __CPROVER_assert(reclaim_need == (a > b ? a - b : static_cast<std::size_t>(0)),
                     "vram_reclaim_deficit_bytes computes exact uncovered shortfall without wrap");
    __CPROVER_assert((reclaim_need <= c) == (static_cast<Wide>(a) <= static_cast<Wide>(b) + c),
                     "reclaim satisfies target iff free plus reclaimed covers need");
    const std::size_t slab_pages = seppia::mem::k_kv_resident_slab_pages;
    const std::size_t slabs = seppia::mem::kv_resident_slab_count(a, slab_pages);
    __CPROVER_assert(static_cast<Wide>(slabs) * slab_pages >= a &&
                         (a == 0 || static_cast<Wide>(slabs - 1) * slab_pages < a),
                     "kv_resident_slab_count is exact ceiling division without 64-bit wrap");
    const std::size_t plane_span = seppia::mem::kv_resident_plane_span_bytes(
        a, mul_scale, seppia::mem::k_kv_resident_plane_align_bytes);
    __CPROVER_assert(plane_span == seppia::mem::k_size_max ||
                         (static_cast<Wide>(plane_span) >= prod &&
                          (plane_span % seppia::mem::k_kv_resident_plane_align_bytes) == 0),
                     "kv_resident_plane_span_bytes aligns exact product or saturates safely");
    const std::size_t page_sz = static_cast<std::size_t>(4096);
    const std::size_t pin_sz = seppia::mem::align_pin_checked_bytes(a, page_sz);
    const Wide pin_rem = a % page_sz;
    const Wide pin_exact = static_cast<Wide>(a) + (pin_rem == 0 ? zero : (page_sz - pin_rem));
    __CPROVER_assert((pin_sz == 0) == (a == 0 || pin_exact > max_size) &&
                         (pin_sz == 0 || (pin_sz == pin_exact && (pin_sz % page_sz) == 0)),
                     "align_pin_checked_bytes returns zero iff empty or overflow and aligns otherwise");
    const std::size_t bound_usable = seppia::mem::usable_with_floor(a, b, c, d, e);
    __CPROVER_assert(bound_usable <= a && bound_usable <= seppia::mem::sat_sub(a, b),
                     "usable_with_floor never exceeds physical free above floor");

    bool flag0, flag1, flag2, flag3;
    __CPROVER_havoc_object(&flag0);
    __CPROVER_havoc_object(&flag1);
    __CPROVER_havoc_object(&flag2);
    __CPROVER_havoc_object(&flag3);

    seppia::mem::DeviceCapacityInput dci{};
    dci.reported_free_bytes = a;
    dci.total_bytes = b;
    dci.owned_bytes = c;
    dci.nvml_process_usage_bytes = d;
    dci.has_nvml_process_usage = flag0;
    dci.external_baseline_used_bytes = e;
    dci.has_external_baseline = flag1;
    dci.graph_pool_reserved_bytes = d & static_cast<std::size_t>(0xFFFFFFFFu);
    dci.default_mempool_reserved_bytes = e & static_cast<std::size_t>(0xFFFFFFFFu);
    dci.is_unified_memory = flag2;
    dci.host_total_ram_bytes = c;
    const seppia::mem::DeviceCapacity dc = seppia::mem::observe_device_capacity(dci);
    __CPROVER_assert(dc.free_bytes <= dci.reported_free_bytes,
                     "observe_device_capacity never exceeds reported_free_bytes");
    __CPROVER_assert(dc.free_bytes <= seppia::mem::sat_sub(dc.cap_bytes, dci.owned_bytes),
                     "observe_device_capacity respects cap minus owned_bytes");
    __CPROVER_assert(!dci.has_nvml_process_usage ||
                         dc.free_bytes <=
                             seppia::mem::sat_sub(dc.cap_bytes, dci.nvml_process_usage_bytes),
                     "observe_device_capacity enforces WDDM spill cap via NVML process usage");
    const std::size_t dc_pools =
        seppia::mem::sat_add(dci.graph_pool_reserved_bytes, dci.default_mempool_reserved_bytes);
    __CPROVER_assert(dc.used_bytes >= seppia::mem::sat_add(dci.owned_bytes, dc_pools),
                     "observe_device_capacity preserves pool reservations in telemetry used_bytes");
    __CPROVER_assert(dc.accounted_used_bytes >= dci.owned_bytes &&
                         (!dci.has_nvml_process_usage ||
                          dc.accounted_used_bytes >= dci.nvml_process_usage_bytes),
                     "observe_device_capacity accounted_used_bytes lower-bounds owned and NVML usage");
    const bool discrete_no_nvml_valid =
        !dci.has_nvml_process_usage && !dci.is_unified_memory &&
        dci.reported_free_bytes <= dci.total_bytes &&
        dci.owned_bytes <= dci.total_bytes - dci.reported_free_bytes;
    __CPROVER_assert(!discrete_no_nvml_valid || dc.free_bytes == dci.reported_free_bytes,
                     "observe_device_capacity never double-subtracts pool reservations from free");

    seppia::mem::VramProbeInput vp{};
    vp.cuda_free_bytes = a;
    vp.nvml_free_bytes = b;
    vp.has_nvml_free = flag0;
    vp.total_vram_bytes = c;
    vp.host_effective_avail_bytes = d;
    vp.is_wddm = flag1;
    vp.is_unified_memory = flag2;
    vp.explicit_reserve_bytes = e;
    vp.has_explicit_reserve = flag3;
    vp.user_vram_budget_bytes = c;
    vp.process_used_bytes = d;
    const seppia::mem::VramHeadroom vh = seppia::mem::plan_headroom(vp);
    __CPROVER_assert(vh.free_bytes <= a && (!flag0 || vh.free_bytes <= b) &&
                         (!flag2 || vh.free_bytes <= d),
                     "plan_headroom free_bytes bounds cuda, nvml, and UMA host memory");
    __CPROVER_assert(vh.startup_floor_bytes >= vh.steady_floor_bytes &&
                         (!flag3 || (vh.steady_floor_bytes == e && vh.startup_floor_bytes == e)),
                     "plan_headroom honors explicit_reserve and startup_floor >= steady_floor");
    __CPROVER_assert(vh.usable_startup_bytes <= vh.usable_steady_bytes &&
                         vh.usable_steady_bytes <= vh.free_bytes,
                     "plan_headroom usable_startup <= usable_steady <= free");

    const std::size_t eff_b = seppia::mem::effective_vram_budget_bytes(a, b);
    __CPROVER_assert(eff_b <= a && (a == 0 || eff_b > 0),
                     "effective_vram_budget_bytes never exceeds user budget or underflows to zero");

    seppia::mem::PinBudgetInput pb{};
    pb.total_ram_bytes = a;
    pb.available_ram_bytes = b;
    pb.effective_available_ram_bytes = b;
    pb.commit_available_bytes = c;
    pb.pinned_bytes = d;
    pb.pin_limit_bytes = e;
    pb.pin_headroom_bytes = static_cast<std::size_t>(64) << 20;
    pb.has_pin_limit_override = flag0;
    pb.is_windows = flag1;
    pb.is_wddm_host = flag2;
    pb.is_unified_memory = flag3;
    pb.platform_pin_budget_bytes = c;
    pb.has_platform_pin_budget = !flag0;
    const seppia::mem::HostPinBudget hp = seppia::mem::plan_pin_budget(pb);
    __CPROVER_assert(!flag3 || (hp.usable_bytes == 0 && hp.effective_cap_bytes == 0),
                     "plan_pin_budget returns zero usable pin budget on unified memory");
    __CPROVER_assert(hp.usable_bytes <= seppia::mem::sat_sub(e, d) &&
                         hp.effective_cap_bytes <= e,
                     "plan_pin_budget respects pin_limit minus already-pinned bytes");
    __CPROVER_assert(flag3 || hp.usable_bytes <= seppia::mem::sat_sub(b, hp.avail_headroom_bytes),
                     "plan_pin_budget preserves avail_headroom_bytes");

    seppia::mem::KvExtentInput kvi{};
    kvi.pages = a & static_cast<std::size_t>(0xFFFF);
    kvi.fixed_bytes = 4096;
    kvi.granularity_bytes = static_cast<std::size_t>(2) << 20;
    kvi.k_stride_bytes = 65536;
    kvi.k_copies = 4;
    kvi.v_stride_bytes = 65536;
    kvi.v_copies = 4;
    kvi.index_stride_bytes = 4096;
    kvi.index_copies = 4;
    kvi.uses_kv_resident = flag0;
    kvi.resident_slab_pages = seppia::mem::k_kv_resident_slab_pages;
    kvi.resident_plane_align_bytes = seppia::mem::k_kv_resident_plane_align_bytes;
    kvi.host_page_bytes = 4096;
    const seppia::mem::KvExtent kve = seppia::mem::kv_extent(kvi);
    seppia::mem::KvExtentInput kvi_next = kvi;
    kvi_next.pages = kvi.pages + 1;
    const seppia::mem::KvExtent kve_next = seppia::mem::kv_extent(kvi_next);
    __CPROVER_assert(kve.valid && kve_next.valid && kve.vram_bytes >= kvi.fixed_bytes &&
                         kve.vram_bytes <= kve_next.vram_bytes &&
                         kve.host_bytes <= kve_next.host_bytes,
                     "kv_extent is valid and monotone in page count");
    __CPROVER_assert(!flag0 || (kve.host_bytes % 4096 == 0 && (kvi.pages == 0 || kve.host_bytes > 0)),
                     "kv_extent aligns KV-resident host slabs to OS page size");

    seppia::mem::ReconcilePagesInput rpi{};
    rpi.planned_reserved_pages = static_cast<int>(b & static_cast<std::size_t>(0xF)) + 1;
    rpi.initial_mapped_pages = static_cast<int>(c & static_cast<std::size_t>(0x7)) + 1;
    rpi.is_auto_ctx = true;
    rpi.free_vram_bytes = d;
    rpi.steady_floor_bytes = static_cast<std::size_t>(128) << 20;
    rpi.cap_bytes = e;
    rpi.has_cap = flag1;
    rpi.observed_used_bytes = static_cast<std::size_t>(1) << 30;
    rpi.elastic_reclaimable_bytes = static_cast<std::size_t>(256) << 20;
    rpi.host_pin_headroom_bytes = d;
    rpi.host_ram_headroom_bytes = e;
    rpi.kv = kvi;
    const int rec = seppia::mem::reconcile_pages(rpi, 5);
    const int floor_p = rpi.initial_mapped_pages > 1 ? rpi.initial_mapped_pages : 1;
    __CPROVER_assert((rpi.planned_reserved_pages <= floor_p && rec == rpi.planned_reserved_pages) ||
                         (rpi.planned_reserved_pages > floor_p && rec >= floor_p &&
                          rec <= rpi.planned_reserved_pages),
                     "reconcile_pages stays bounded within [initial_mapped, planned_reserved]");
    seppia::mem::KvExtentInput floor_kvi = kvi;
    floor_kvi.pages = static_cast<std::size_t>(floor_p);
    const seppia::mem::KvExtent floor_ext = seppia::mem::kv_extent(floor_kvi);
    const std::size_t rec_raw_free =
        rpi.has_cap
            ? seppia::mem::min_size(
                  seppia::mem::sat_sub(rpi.free_vram_bytes, rpi.steady_floor_bytes),
                  seppia::mem::sat_sub(rpi.cap_bytes, rpi.observed_used_bytes))
            : seppia::mem::sat_sub(rpi.free_vram_bytes, rpi.steady_floor_bytes);
    const std::size_t rec_avail_vram =
        seppia::mem::sat_add(rec_raw_free, rpi.elastic_reclaimable_bytes);
    const std::size_t rec_avail_host =
        seppia::mem::min_size(rpi.host_pin_headroom_bytes, rpi.host_ram_headroom_bytes);
    __CPROVER_assert(rpi.planned_reserved_pages <= floor_p ||
                         seppia::mem::reconcile_pages_fits(rpi, floor_ext, rec, rec_avail_vram,
                                                           rec_avail_host),
                     "reconcile_pages result always fits available VRAM and host headroom");
}

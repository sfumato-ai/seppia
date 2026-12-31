#include "seppia/memory_cost.h"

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
    dci.cuda_free_bytes = a;
    dci.nvml_free_bytes = c;
    dci.has_nvml_free = flag3;
    dci.total_bytes = b;
    dci.owned_bytes = c;
    dci.nvml_process_usage_bytes = d;
    dci.has_nvml_process_usage = flag0;
    dci.external_baseline_used_bytes = e;
    dci.has_external_baseline = flag1;
    dci.graph_pool_reserved_bytes = d & static_cast<std::size_t>(0xFFFFFFFFu);
    dci.default_mempool_reserved_bytes = e & static_cast<std::size_t>(0xFFFFFFFFu);
    dci.is_wddm = flag1;
    dci.is_unified_memory = flag2;
    dci.host_total_ram_bytes = c;
    const std::size_t dci_reported = seppia::mem::physical_free_vram_bytes(
        dci.cuda_free_bytes, dci.nvml_free_bytes, dci.has_nvml_free, dci.is_wddm,
        dci.is_unified_memory);
    const seppia::mem::DeviceCapacity dc = seppia::mem::observe_device_capacity(dci);
    __CPROVER_assert(dc.free_bytes <= dci_reported,
                     "observe_device_capacity never exceeds physical_free_vram_bytes");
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
        dci_reported <= dci.total_bytes &&
        dci.owned_bytes <= dci.total_bytes - dci_reported;
    __CPROVER_assert(!discrete_no_nvml_valid || dc.free_bytes == dci_reported,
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
    const std::size_t vp_physical = seppia::mem::physical_free_vram_bytes(
        vp.cuda_free_bytes, vp.nvml_free_bytes, vp.has_nvml_free, vp.is_wddm,
        vp.is_unified_memory);
    const seppia::mem::VramHeadroom vh = seppia::mem::plan_headroom(vp);
    __CPROVER_assert(vh.free_bytes <= vp_physical && (!flag2 || vh.free_bytes <= d),
                     "plan_headroom free_bytes bounds physical free and UMA host memory");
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
    const seppia::mem::HostPinBudget hp = seppia::mem::compute_pin_budget(pb);
    __CPROVER_assert(!flag3 || (hp.usable_bytes == 0 && hp.effective_cap_bytes == 0),
                     "compute_pin_budget returns zero usable pin budget on unified memory");
    __CPROVER_assert(hp.usable_bytes <= seppia::mem::sat_sub(e, d) &&
                         hp.effective_cap_bytes <= e,
                     "compute_pin_budget respects pin_limit minus already-pinned bytes");
    __CPROVER_assert(flag3 || hp.usable_bytes <= seppia::mem::sat_sub(b, hp.avail_headroom_bytes),
                     "compute_pin_budget preserves avail_headroom_bytes");
    __CPROVER_assert(!flag1 || flag3 ||
                         (hp.commit_headroom_bytes ==
                              seppia::mem::min_size(seppia::mem::k_win_commit_cap_bytes, a / 4) &&
                          hp.usable_bytes <= seppia::mem::sat_sub(c, hp.commit_headroom_bytes)),
                     "compute_pin_budget enforces WDDM 4352 MiB commit cap on Windows");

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

    seppia::mem::KvExtentInput kvi_aux = kvi;
    kvi_aux.granularity_bytes = 0;
    const seppia::mem::KvExtent kve_no_aux = seppia::mem::kv_extent(kvi_aux);
    kvi_aux.aux_stride_bytes = 8192;
    kvi_aux.aux_copies = 4;
    const seppia::mem::KvExtent kve_with_aux = seppia::mem::kv_extent(kvi_aux);
    __CPROVER_assert(kve_no_aux.valid && kve_with_aux.valid &&
                         (kvi_aux.pages == 0 ||
                          (!flag0 && kve_with_aux.vram_bytes > kve_no_aux.vram_bytes) ||
                          (flag0 && kve_with_aux.host_bytes > kve_no_aux.host_bytes &&
                           kve_with_aux.host_bytes % 4096 == 0)),
                     "kv_extent accounts for aux_stride_bytes > 0 in VRAM and KV-resident host");

    seppia::mem::KvExtentInput meta_in{};
    meta_in.k_copies = 4;
    meta_in.v_copies = 4;
    meta_in.page_tokens = 16;
    meta_in.k_stride_bytes = 4096;
    meta_in.v_stride_bytes = 4096;
    meta_in.aux_stride_bytes = 0;
    meta_in.resident_pages = (b & static_cast<std::size_t>(0x1FF)) + 1;
    meta_in.max_selected_blocks_per_row = 32;
    meta_in.sparse_block_tokens = 16;
    meta_in.max_step_rows = 4;
    meta_in.prefill_chunk_tokens = 512;
    const std::size_t meta_res_pages = (a & static_cast<std::size_t>(0x3FF)) + 1;
    const std::size_t meta_lo = seppia::mem::kv_resident_metadata_vram_bytes(meta_in, meta_res_pages);
    const std::size_t meta_hi =
        seppia::mem::kv_resident_metadata_vram_bytes(meta_in, meta_res_pages + 1);
    __CPROVER_assert(meta_lo > 0 && meta_hi >= meta_lo,
                     "kv_resident_metadata_vram_bytes is positive and monotone in reserved_pages");
    seppia::mem::KvExtentInput meta_aux_in = meta_in;
    meta_aux_in.aux_stride_bytes = 2048;
    const std::size_t meta_aux =
        seppia::mem::kv_resident_metadata_vram_bytes(meta_aux_in, meta_res_pages);
    __CPROVER_assert(meta_aux >= meta_lo,
                     "kv_resident_metadata_vram_bytes is monotone in aux_stride_bytes");

    seppia::mem::KvExtentInput kvp_in = kvi;
    kvp_in.aux_stride_bytes = 4096;
    kvp_in.aux_copies = 4;
    kvp_in.resident_pages = flag0 ? static_cast<std::size_t>(64) : static_cast<std::size_t>(0);
    kvp_in.page_tokens = 16;
    kvp_in.max_selected_blocks_per_row = 16;
    kvp_in.sparse_block_tokens = 16;
    kvp_in.max_step_rows = 2;
    kvp_in.prefill_chunk_tokens = 256;
    const std::size_t phase_init_p = (b & static_cast<std::size_t>(0x3F)) + 1;
    const std::size_t phase_res_p = phase_init_p + (c & static_cast<std::size_t>(0x3F));
    const seppia::mem::KvBytes kvb = seppia::mem::kv_phase_bytes(kvp_in, phase_res_p, phase_init_p);
    const std::size_t expected_meta =
        flag0 ? seppia::mem::kv_resident_metadata_vram_bytes(kvp_in, phase_res_p)
              : static_cast<std::size_t>(0);
    __CPROVER_assert(kvb.valid && kvb.initial_vram_bytes <= kvb.reserved_vram_bytes &&
                         kvb.reserved_vram_bytes - kvb.initial_vram_bytes == kvb.grow_vram_bytes &&
                         kvb.initial_host_bytes <= kvb.reserved_host_bytes &&
                         kvb.reserved_host_bytes - kvb.initial_host_bytes == kvb.grow_host_bytes &&
                         kvb.initial_vram_bytes >= expected_meta,
                     "kv_phase_bytes conserves initial+grow and includes kv_resident_metadata_vram_bytes");

    kvp_in.pages = phase_init_p;
    const seppia::mem::KvExtent kvp_ext_lo = seppia::mem::kv_extent(kvp_in);
    kvp_in.pages = phase_res_p;
    const seppia::mem::KvExtent kvp_ext_hi = seppia::mem::kv_extent(kvp_in);
    __CPROVER_assert(kvp_ext_lo.valid && kvp_ext_hi.valid &&
                         kvp_ext_hi.vram_bytes >= kvp_ext_lo.vram_bytes &&
                         kvp_ext_hi.host_bytes >= kvp_ext_lo.host_bytes &&
                         (!flag0 || kvp_ext_hi.vram_bytes >= expected_meta),
                     "kv_extent includes kv_resident_metadata_vram_bytes and stays monotone");

    const seppia::mem::HostLoadCost hlc =
        seppia::mem::host_load_cost(a, b, c, d, e, a, flag0);
    __CPROVER_assert(hlc.load_pin_bytes <= hlc.load_ram_bytes &&
                         (flag0 ? hlc.load_pin_bytes == hlc.load_ram_bytes
                                : hlc.load_pin_bytes == hlc.pinned_aux_bytes),
                     "host_load_cost keeps load_pin_bytes bounded by load_ram_bytes");

    seppia::mem::Budget bud;
    bud.vram_free_bytes = a;
    bud.vram_floor_bytes = b;
    bud.vram_cap_bytes = c;
    bud.vram_owned_bytes = d;
    bud.host_ram_free_bytes = a;
    bud.host_commit_free_bytes = b;
    bud.host_pin_free_bytes = c;
    const std::size_t bud_vram = seppia::mem::budget_vram_usable_bytes(bud, e);
    const std::size_t bud_pin = seppia::mem::budget_host_pin_usable_bytes(bud, d, e);
    __CPROVER_assert(bud_vram <= seppia::mem::sat_sub(a, b) &&
                         bud_pin <= seppia::mem::sat_sub(c, d) &&
                         bud_pin <= seppia::mem::sat_sub(a, e) &&
                         bud_pin <= seppia::mem::sat_sub(b, e),
                     "Budget bounds VRAM above floor and host pin across ram/commit/pin");

    seppia::mem::PoolGeometryInput pgi{};
    const int sym_pt = (a & static_cast<std::size_t>(1))
                           ? ((a & static_cast<std::size_t>(2)) ? 64 : 32)
                           : 16;
    pgi.ctx_tokens = static_cast<int>((b & static_cast<std::size_t>(0xFFFF)) + 1);
    pgi.page_tokens = sym_pt;
    pgi.floor_tokens = static_cast<int>(c & static_cast<std::size_t>(0x1FFF));
    pgi.steady_tokens = seppia::mem::k_kv_grow_steady_tokens;
    pgi.tail_pages = static_cast<int>(d & static_cast<std::size_t>(0x1F));
    pgi.is_growing = flag0;
    const seppia::mem::PoolGeometry pg = seppia::mem::make_pool_geometry(pgi);
    __CPROVER_assert(seppia::mem::pool_is_valid(pg) &&
                         seppia::mem::pool_usable_capacity_tokens(pg) >=
                             static_cast<int64_t>(pg.ctx_tokens) &&
                         static_cast<int64_t>(seppia::mem::pool_usable_pages(pg) - 1) *
                                 static_cast<int64_t>(sym_pt) <
                             static_cast<int64_t>(pg.ctx_tokens),
                     "make_pool_geometry produces exact ceiling usable pages for ctx_tokens");
    __CPROVER_assert(pg.reserved_pages > pg.tail_pages && pg.floor_pages >= 1 &&
                         pg.floor_pages <= pg.initial_mapped_pages &&
                         pg.initial_mapped_pages <= pg.reserved_pages &&
                         seppia::mem::pool_initial_mapped_tokens(pg) <=
                             static_cast<int64_t>(pg.ctx_tokens) &&
                         (flag0 || pg.initial_mapped_pages == pg.reserved_pages),
                     "make_pool_geometry enforces floor <= initial <= reserved and tail headroom");

    seppia::mem::PoolGeometryInput pgi_tiny{};
    pgi_tiny.ctx_tokens = 1;
    pgi_tiny.page_tokens = 64;
    pgi_tiny.floor_tokens = 1;
    pgi_tiny.steady_tokens = seppia::mem::k_kv_grow_steady_tokens;
    pgi_tiny.tail_pages = static_cast<int>(d & static_cast<std::size_t>(0x1F));
    pgi_tiny.is_growing = flag1;
    const seppia::mem::PoolGeometry pg_tiny = seppia::mem::make_pool_geometry(pgi_tiny);
    __CPROVER_assert(seppia::mem::pool_is_valid(pg_tiny) &&
                         pg_tiny.reserved_pages == 1 + pgi_tiny.tail_pages &&
                         seppia::mem::pool_usable_pages(pg_tiny) == 1 &&
                         pg_tiny.initial_mapped_pages == (flag1 ? 1 : 1 + pgi_tiny.tail_pages) &&
                         seppia::mem::pool_initial_mapped_tokens(pg_tiny) == 1,
                     "make_pool_geometry handles ctx=1 page_tokens=64 with optional SealKV tail");

    seppia::mem::PoolGeometryInput pgi_ovf{};
    pgi_ovf.ctx_tokens = 2147483647;
    pgi_ovf.page_tokens = 1;
    pgi_ovf.tail_pages = 1;
    const seppia::mem::PoolGeometry pg_ovf = seppia::mem::make_pool_geometry(pgi_ovf);
    __CPROVER_assert(!seppia::mem::pool_is_valid(pg_ovf) && pg_ovf.reserved_pages == 0,
                     "make_pool_geometry rejects int32 page overflow without wrap");

    const int next_tail = static_cast<int>(e & static_cast<std::size_t>(0x1F));
    const seppia::mem::PoolGeometry pg_ret =
        seppia::mem::retarget_pool_geometry_tail(pg, next_tail, !flag0);
    __CPROVER_assert(seppia::mem::pool_is_valid(pg_ret) && pg_ret.tail_pages == next_tail &&
                         seppia::mem::pool_usable_pages(pg_ret) ==
                             seppia::mem::pool_usable_pages(pg),
                     "retarget_pool_geometry_tail preserves validity and usable page count");

    const int clamp_below_init = pg.initial_mapped_pages > 1 ? pg.initial_mapped_pages - 1 : 0;
    const seppia::mem::PoolGeometry pg_c_init =
        seppia::mem::clamp_pool_geometry_pages(pg, clamp_below_init);
    __CPROVER_assert(pg_c_init.reserved_pages >= pg.initial_mapped_pages &&
                         pg_c_init.initial_mapped_pages == pg.initial_mapped_pages,
                     "clamp_pool_geometry_pages never shrinks below initial_mapped_pages");

    const int clamp_below_tail = pg.tail_pages;
    const seppia::mem::PoolGeometry pg_c_tail =
        seppia::mem::clamp_pool_geometry_pages(pg, clamp_below_tail);
    __CPROVER_assert(pg_c_tail.reserved_pages >= pg.tail_pages + 1 &&
                         seppia::mem::pool_usable_pages(pg_c_tail) >= 1,
                     "clamp_pool_geometry_pages never shrinks to or below tail_pages");

    const int sym_clamp = static_cast<int>(e & static_cast<std::size_t>(0xFFF));
    const seppia::mem::PoolGeometry pg_clamped =
        seppia::mem::clamp_pool_geometry_pages(pg, sym_clamp);
    __CPROVER_assert(seppia::mem::pool_is_valid(pg_clamped) &&
                         pg_clamped.reserved_pages <= pg.reserved_pages &&
                         pg_clamped.ctx_tokens <= pg.ctx_tokens &&
                         pg_clamped.reserved_pages >= pg.initial_mapped_pages &&
                         pg_clamped.reserved_pages >= pg.tail_pages + 1,
                     "clamp_pool_geometry_pages preserves validity and monotonic bounds");

    seppia::mem::PoolGeometryInput pgi_huge{};
    pgi_huge.ctx_tokens = 1 << 28;
    pgi_huge.page_tokens = 64;
    pgi_huge.floor_tokens = 64;
    pgi_huge.steady_tokens = 8192;
    pgi_huge.tail_pages = 15;
    pgi_huge.is_growing = true;
    const seppia::mem::PoolGeometry pg_huge = seppia::mem::make_pool_geometry(pgi_huge);
    const seppia::mem::PoolGeometry pg_huge_clamped =
        seppia::mem::clamp_pool_geometry_pages(pg_huge, 1 << 21);
    __CPROVER_assert(seppia::mem::pool_is_valid(pg_huge) &&
                         seppia::mem::pool_is_valid(pg_huge_clamped) &&
                         seppia::mem::pool_reserved_capacity_tokens(pg_huge_clamped) ==
                             static_cast<int64_t>(pg_huge_clamped.reserved_pages) * 64 &&
                         seppia::mem::pool_usable_capacity_tokens(pg_huge_clamped) >=
                             static_cast<int64_t>(pg_huge_clamped.ctx_tokens),
                     "PoolGeometry 64-bit token arithmetic has zero int32 multiplication overflow");

    const seppia::mem::PoolGeometry pg_clamped_twice =
        seppia::mem::clamp_pool_geometry_pages(pg_clamped, sym_clamp);
    __CPROVER_assert(pg_clamped_twice == pg_clamped,
                     "clamp_pool_geometry_pages is idempotent");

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
    const std::size_t rec_avail_vram = seppia::mem::reconcile_avail_vram_bytes(rpi);
    const std::size_t rec_avail_host =
        seppia::mem::min_size(rpi.host_pin_headroom_bytes, rpi.host_ram_headroom_bytes);
    seppia::mem::KvBytes rec_phase = {0, 0, 0, 0, 0, 0, false};
    if (rec > floor_p) {
        rec_phase = seppia::mem::kv_phase_bytes(rpi.kv, static_cast<std::size_t>(rec),
                                                static_cast<std::size_t>(floor_p));
    }
    __CPROVER_assert(
        rpi.planned_reserved_pages <= floor_p || rec == floor_p ||
            (rec_phase.valid &&
             (rec_phase.grow_vram_bytes == 0 ||
              (static_cast<Wide>(rec_phase.grow_vram_bytes) +
                       static_cast<Wide>(rpi.steady_floor_bytes) <=
                   static_cast<Wide>(rpi.free_vram_bytes) +
                       static_cast<Wide>(rpi.elastic_reclaimable_bytes) &&
               (!rpi.has_cap ||
                static_cast<Wide>(rpi.observed_used_bytes) +
                        static_cast<Wide>(rec_phase.grow_vram_bytes) <=
                    static_cast<Wide>(rpi.cap_bytes) +
                        static_cast<Wide>(rpi.elastic_reclaimable_bytes)))) &&
             (!rpi.kv.uses_kv_resident || rec_phase.grow_host_bytes <= rec_avail_host)),
        "reconcile_pages conserves true 128-bit VRAM floor/cap and KV-resident host headroom");
    __CPROVER_assert(rpi.planned_reserved_pages <= floor_p || rec == rpi.planned_reserved_pages ||
                         !seppia::mem::reconcile_pages_fits(rpi, floor_p, rec + 1, rec_avail_vram,
                                                            rec_avail_host),
                     "reconcile_pages is optimal: rec + 1 cannot fit whenever clamped");

    seppia::mem::ReconcilePagesInput rpi_more_vram = rpi;
    rpi_more_vram.free_vram_bytes =
        seppia::mem::sat_add(rpi.free_vram_bytes, a & static_cast<std::size_t>(0xFFFFFFFu));
    rpi_more_vram.elastic_reclaimable_bytes =
        seppia::mem::sat_add(rpi.elastic_reclaimable_bytes, c & static_cast<std::size_t>(0xFFFFFFu));
    const int rec_more_vram = seppia::mem::reconcile_pages(rpi_more_vram, 5);
    __CPROVER_assert(rec_more_vram >= rec,
                     "reconcile_pages is monotonically non-decreasing in VRAM and reclaimable headroom");

    seppia::mem::ReconcilePagesInput rpi_more_host = rpi;
    rpi_more_host.host_pin_headroom_bytes =
        seppia::mem::sat_add(rpi.host_pin_headroom_bytes, a & static_cast<std::size_t>(0xFFFFFFFu));
    const int rec_more_host = seppia::mem::reconcile_pages(rpi_more_host, 5);
    __CPROVER_assert(rec_more_host >= rec,
                     "reconcile_pages is monotonically non-decreasing in host pin headroom");

    seppia::mem::ReconcilePagesInput rpi_fixed = rpi;
    rpi_fixed.is_auto_ctx = false;
    __CPROVER_assert(seppia::mem::reconcile_pages(rpi_fixed, 5) == rpi_fixed.planned_reserved_pages,
                     "reconcile_pages leaves explicit fixed-ctx reservation untouched");

    const std::size_t total_ex = (a & static_cast<std::size_t>(0xFF)) + 1;
    const std::size_t res_ex = b % (total_ex + 1);
    const std::size_t base_tier = c & static_cast<std::size_t>(0x7);
    const std::size_t eff_tier =
        seppia::mem::effective_tier_order(base_tier, flag0, res_ex, total_ex);
    const bool promotes85 = flag0 && base_tier > 1 && (res_ex * 100 >= total_ex * 85);
    __CPROVER_assert((promotes85 ? eff_tier == 1 : eff_tier == base_tier) &&
                         eff_tier <= base_tier &&
                         (!flag0 || eff_tier >= seppia::mem::min_size(base_tier, 1)),
                     "effective_tier_order promotes to tier 1 iff >= 85% resident");

    seppia::mem::ChoiceRank winner{};
    winner.ctx_tokens = static_cast<int>(a & static_cast<std::size_t>(0xFFFF));
    winner.profile_order = b & static_cast<std::size_t>(0xF);
    winner.protected_work[0] = static_cast<int>(c & static_cast<std::size_t>(0xFF));
    winner.protected_work[3] = static_cast<int>(d & static_cast<std::size_t>(0xFF));
    winner.uses_kv_resident = flag3;
    winner.is_fully_resident = flag1;
    winner.tier_order = d & static_cast<std::size_t>(0x7);
    winner.has_pinned_host_table = flag2;
    winner.allows_direct_dispatch = ((a >> 24) & static_cast<std::size_t>(1)) != 0;
    winner.working_set_order = b & static_cast<std::size_t>(0x7);
    winner.resident_experts = e & static_cast<std::size_t>(0xFF);
    winner.min_cached_slots = static_cast<int>(a & static_cast<std::size_t>(0xFF));
    winner.vision_order = c & static_cast<std::size_t>(0x3);
    winner.active_slots = static_cast<int>((c & static_cast<std::size_t>(0x3F)) + 1);
    winner.upgrade_order = d & static_cast<std::size_t>(0x7);
    winner.checkpoint_slots = static_cast<int>(e & static_cast<std::size_t>(0xF));

    seppia::mem::ChoiceUpperBound ub{};
    ub.max_ctx_tokens = static_cast<int>(b & static_cast<std::size_t>(0xFFFF));
    ub.min_profile_order = c & static_cast<std::size_t>(0xF);
    ub.can_beat_protected_work = flag1;
    ub.must_use_kv_resident = !flag2 && flag3;
    ub.can_be_fully_resident = flag2;
    ub.min_tier_order = base_tier;
    ub.can_promote_direct_elastic_gpu = flag0;
    ub.can_have_pinned_host_table = flag3;
    ub.can_allow_direct_dispatch = ((b >> 24) & static_cast<std::size_t>(1)) != 0;
    ub.min_working_set_order = e & static_cast<std::size_t>(0x7);
    ub.max_resident_experts = total_ex;
    ub.max_min_cached_slots = static_cast<int>(d & static_cast<std::size_t>(0xFF));
    ub.min_vision_order = a & static_cast<std::size_t>(0x3);
    ub.max_active_slots = static_cast<int>((a & static_cast<std::size_t>(0x3F)) + 1);
    ub.min_upgrade_order = c & static_cast<std::size_t>(0x7);
    ub.max_checkpoint_slots = static_cast<int>(b & static_cast<std::size_t>(0xF));

    seppia::mem::ChoiceRank cand{};
    cand.ctx_tokens = ub.max_ctx_tokens - static_cast<int>(e & static_cast<std::size_t>(0x3));
    if (cand.ctx_tokens < 0) cand.ctx_tokens = 0;
    cand.profile_order = ub.min_profile_order + (a & static_cast<std::size_t>(0x3));
    cand.protected_work[0] =
        ub.can_beat_protected_work ? winner.protected_work[0] + 1 : winner.protected_work[0];
    cand.protected_work[3] =
        ub.can_beat_protected_work ? winner.protected_work[3] + 1 : winner.protected_work[3];
    cand.uses_kv_resident = ub.must_use_kv_resident || !flag0;
    cand.is_fully_resident = ub.can_be_fully_resident && (res_ex == total_ex);
    cand.tier_order = eff_tier;
    cand.has_pinned_host_table = ub.can_have_pinned_host_table && flag1;
    cand.allows_direct_dispatch =
        ub.can_allow_direct_dispatch && (((c >> 24) & static_cast<std::size_t>(1)) != 0);
    cand.working_set_order = ub.min_working_set_order + (b & static_cast<std::size_t>(0x3));
    cand.resident_experts = res_ex;
    cand.min_cached_slots =
        ub.max_min_cached_slots > 0 ? ub.max_min_cached_slots - 1 : ub.max_min_cached_slots;
    cand.vision_order = ub.min_vision_order + (c & static_cast<std::size_t>(0x3));
    cand.active_slots = ub.max_active_slots;
    cand.upgrade_order = ub.min_upgrade_order + (d & static_cast<std::size_t>(0x3));
    cand.checkpoint_slots = ub.max_checkpoint_slots;

    __CPROVER_assert(seppia::mem::compare_choice_rank(cand, winner) < 0 ||
                         seppia::mem::can_outrank(ub, winner),
                     "can_outrank is sound over all bounded candidates including >= 85% tier promotion");

    seppia::mem::ChoiceRank dual_off_winner{};
    dual_off_winner.ctx_tokens = 1048576;
    dual_off_winner.profile_order = 0;
    dual_off_winner.protected_work[0] = 4096;
    dual_off_winner.protected_work[1] = 1;
    dual_off_winner.protected_work[2] = 2;
    dual_off_winner.protected_work[3] = 48;
    dual_off_winner.is_fully_resident = true;
    dual_off_winner.tier_order = 1;
    dual_off_winner.has_pinned_host_table = true;
    dual_off_winner.allows_direct_dispatch = false;
    dual_off_winner.working_set_order = 0;
    dual_off_winner.active_slots = 4;
    dual_off_winner.upgrade_order = 0;
    dual_off_winner.checkpoint_slots = 2;
    seppia::mem::ChoiceRank dual_on_cand = dual_off_winner;
    dual_on_cand.allows_direct_dispatch = true;
    dual_on_cand.working_set_order = 1;
    dual_on_cand.active_slots = 2;
    dual_on_cand.upgrade_order = 2;
    dual_on_cand.checkpoint_slots = 1;
    __CPROVER_assert(seppia::mem::compare_choice_rank(dual_on_cand, dual_off_winner) > 0,
                     "allows_direct_dispatch outranks working_set_order, active_slots, upgrade_order, and checkpoint_slots");
    seppia::mem::ChoiceUpperBound dual_on_ub{};
    dual_on_ub.max_ctx_tokens = 1048576;
    dual_on_ub.min_profile_order = 0;
    dual_on_ub.can_beat_protected_work = false;
    dual_on_ub.must_use_kv_resident = false;
    dual_on_ub.can_be_fully_resident = true;
    dual_on_ub.min_tier_order = 1;
    dual_on_ub.can_have_pinned_host_table = true;
    dual_on_ub.can_allow_direct_dispatch = true;
    dual_on_ub.min_working_set_order = 2;
    dual_on_ub.max_active_slots = 2;
    dual_on_ub.min_upgrade_order = 2;
    dual_on_ub.max_checkpoint_slots = 1;
    __CPROVER_assert(seppia::mem::can_outrank(dual_on_ub, dual_off_winner),
                     "can_outrank never prunes direct-dispatch-ready candidate against non-direct winner with more active slots");

    seppia::mem::ChoiceRank kv_res_winner{};
    kv_res_winner.ctx_tokens = 1048576;
    kv_res_winner.profile_order = 0;
    kv_res_winner.protected_work[0] = 4096;
    kv_res_winner.protected_work[1] = 4;
    kv_res_winner.protected_work[2] = 1;
    kv_res_winner.protected_work[3] = 128;
    kv_res_winner.uses_kv_resident = true;
    kv_res_winner.is_fully_resident = true;
    seppia::mem::ChoiceRank vmm_cand = kv_res_winner;
    vmm_cand.uses_kv_resident = false;
    vmm_cand.protected_work[3] = 64;
    vmm_cand.is_fully_resident = false;
    __CPROVER_assert(seppia::mem::compare_choice_rank(vmm_cand, kv_res_winner) > 0,
                     "!uses_kv_resident outranks kv_resident above verify/neural/residency");
    seppia::mem::ChoiceUpperBound vmm_ub{};
    vmm_ub.max_ctx_tokens = 1048576;
    vmm_ub.min_profile_order = 0;
    vmm_ub.can_beat_protected_work = false;
    vmm_ub.must_use_kv_resident = false;
    vmm_ub.can_be_fully_resident = false;
    __CPROVER_assert(seppia::mem::can_outrank(vmm_ub, kv_res_winner),
                     "can_outrank never prunes non-kv_resident candidate against kv_resident winner");

    seppia::mem::ChoiceRank hybrid_winner{};
    hybrid_winner.ctx_tokens = 65536;
    hybrid_winner.profile_order = 0;
    hybrid_winner.is_fully_resident = false;
    hybrid_winner.tier_order = 2;
    seppia::mem::ChoiceUpperBound gpu_elastic_ub{};
    gpu_elastic_ub.max_ctx_tokens = 65536;
    gpu_elastic_ub.min_profile_order = 0;
    gpu_elastic_ub.can_beat_protected_work = false;
    gpu_elastic_ub.can_be_fully_resident = false;
    gpu_elastic_ub.min_tier_order = 3;
    gpu_elastic_ub.can_promote_direct_elastic_gpu = true;
    __CPROVER_assert(seppia::mem::can_outrank(gpu_elastic_ub, hybrid_winner),
                     "can_outrank never prunes direct elastic GPU >= 85% candidate against tier-2 hybrid");

    const bool strict_worse =
        ub.max_ctx_tokens < winner.ctx_tokens ||
        (ub.max_ctx_tokens == winner.ctx_tokens && ub.min_profile_order > winner.profile_order);
    __CPROVER_assert(!strict_worse || !seppia::mem::can_outrank(ub, winner),
                     "can_outrank prunes branches strictly worse in ctx_tokens or profile_order");
}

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

    __CPROVER_assert(seppia::vram::sat_add(a, b) == (sum > max_size ? max_size : sum),
                     "sum saturates only on overflow");
    __CPROVER_assert(seppia::vram::sat_sub(a, b) == (a >= b ? a - b : static_cast<std::size_t>(0)),
                     "subtraction cannot wrap");
    const Wide steady = static_cast<Wide>(b) + c;
    const Wide peak = steady > a ? steady : static_cast<Wide>(a);
    __CPROVER_assert(seppia::vram::phase_peak(a, b, c) == (peak > max_size ? max_size : peak),
                     "exclusive phases take exactly their maximum simultaneous allocation");
    __CPROVER_assert(seppia::vram::fits(e, 0, 0, 0, 0), "empty allocation always fits");
    const bool tail_fits = a <= e && seppia::vram::fits(e - a, b, c, d, 0);
    __CPROVER_assert(seppia::vram::fits(e, a, b, c, d) == tail_fits,
                     "admission is equivalent to removing one affordable charge");
    __CPROVER_assert((a <= e && b <= e - a) == (sum <= e),
                     "one affordable charge preserves exact remaining capacity");
    const Wide usable = seppia::vram::usable_with_floor(a, b, c, d);
    const Wide cost = static_cast<Wide>(e) + d;
    const bool admissible = cost + b <= a && (c == 0 || cost <= c);
    __CPROVER_assert(e == 0 || (e <= usable) == admissible,
                     "floor and budget cap admit exactly the positive affordable requests");
    const Wide after_owned = seppia::vram::usable_with_floor(a, b, c, 0, d);
    const bool admissible_owned = static_cast<Wide>(e) + b <= a && (c == 0 || cost <= c);
    __CPROVER_assert(e == 0 || (e <= after_owned) == admissible_owned,
                     "owned bytes constrain only the cap and never increase physical free");
    const std::size_t deficit = seppia::gpu::unbacked_growth_bytes(a, b, c);
    const Wide covered = static_cast<Wide>(b) + c;
    const Wide due = covered < a ? static_cast<Wide>(a) - covered : zero;
    __CPROVER_assert(deficit == due, "growth charges exactly the uncovered mapped extent");
    __CPROVER_assert((deficit <= d) == (a <= covered + d),
                     "growth fits exactly when mapped plus reclaimed plus free covers the target");
    __CPROVER_assert(deficit == 0 || covered + deficit - 1 < a,
                     "one byte below the growth charge cannot satisfy the target");

    const Wide prod = static_cast<Wide>(a) * b;
    __CPROVER_assert(seppia::vram::sat_mul(a, b) == (prod > max_size ? max_size : prod),
                     "product saturates only on 64-bit overflow");
    const std::size_t align = static_cast<std::size_t>(256);
    const std::size_t aligned = seppia::vram::align_up_sat(a, align);
    __CPROVER_assert(aligned >= a && (aligned == seppia::vram::k_size_max || (aligned % align) == 0),
                     "align_up_sat never wraps and aligns whenever unsaturated");
    __CPROVER_assert(!seppia::vram::has_ram_headroom_bytes(0, b, c, d),
                     "has_ram_headroom_bytes fails closed when total_bytes is zero");
    const bool headroom_ok = (a > 0) && (c > 0) && (static_cast<Wide>(c) + d <= b);
    __CPROVER_assert(seppia::vram::has_ram_headroom_bytes(a, b, c, d) == headroom_ok,
                     "has_ram_headroom_bytes admits exactly positive requests leaving headroom");
    __CPROVER_assert(a > b || seppia::vram::usable_with_floor(a, c, d, e, 0) <=
                                  seppia::vram::usable_with_floor(b, c, d, e, 0),
                     "usable_with_floor is monotonically non-decreasing in free_bytes");
    __CPROVER_assert(c > d || seppia::gpu::unbacked_growth_bytes(a, b, d) <=
                                  seppia::gpu::unbacked_growth_bytes(a, b, c),
                     "unbacked_growth_bytes is monotonically non-increasing in reclaimable");
    const std::size_t reclaim_need = seppia::vram::vram_reclaim_deficit_bytes(a, b);
    __CPROVER_assert(reclaim_need == (a > b ? a - b : static_cast<std::size_t>(0)),
                     "vram_reclaim_deficit_bytes computes exact uncovered shortfall without wrap");
    __CPROVER_assert((reclaim_need <= c) == (static_cast<Wide>(a) <= static_cast<Wide>(b) + c),
                     "reclaim satisfies target iff free plus reclaimed covers need");
    const std::size_t slab_pages = b > 0 ? b : static_cast<std::size_t>(1);
    const std::size_t slabs = seppia::vram::kv_resident_slab_count(a, slab_pages);
    __CPROVER_assert(static_cast<Wide>(slabs) * slab_pages >= a &&
                         (a == 0 || static_cast<Wide>(slabs - 1) * slab_pages < a),
                     "kv_resident_slab_count is exact ceiling division without 64-bit wrap");
    const std::size_t plane_span =
        seppia::vram::kv_resident_plane_span_bytes(a, b, seppia::vram::k_kv_resident_plane_align_bytes);
    __CPROVER_assert(plane_span == seppia::vram::k_size_max ||
                         (static_cast<Wide>(plane_span) >= prod &&
                          (plane_span % seppia::vram::k_kv_resident_plane_align_bytes) == 0),
                     "kv_resident_plane_span_bytes aligns exact product or saturates safely");
    const std::size_t page_sz = static_cast<std::size_t>(4096);
    const std::size_t pin_sz = seppia::vram::align_pin_checked_bytes(a, page_sz);
    const Wide pin_rem = a % page_sz;
    const Wide pin_exact = static_cast<Wide>(a) + (pin_rem == 0 ? zero : (page_sz - pin_rem));
    __CPROVER_assert((pin_sz == 0) == (a == 0 || pin_exact > max_size) &&
                         (pin_sz == 0 || (pin_sz == pin_exact && (pin_sz % page_sz) == 0)),
                     "align_pin_checked_bytes returns zero iff empty or overflow and aligns otherwise");
    const std::size_t bound_usable = seppia::vram::usable_with_floor(a, b, c, d, e);
    __CPROVER_assert(bound_usable <= a && bound_usable <= seppia::vram::sat_sub(a, b),
                     "usable_with_floor never exceeds physical free above floor");
}

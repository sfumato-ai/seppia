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
    const bool admissible = cost + b <= a &&
                            (c == 0 || cost + seppia::vram::k_ctx_overhead_bytes <= c);
    __CPROVER_assert(e == 0 || (e <= usable) == admissible,
                     "floor and budget cap admit exactly the positive affordable requests");
    const std::size_t floor = seppia::vram::effective_floor_bytes(b, a, c);
    __CPROVER_assert(floor >= b && usable == (static_cast<Wide>(floor) + d <= a
                                                 ? a - floor - d : static_cast<std::size_t>(0)),
                     "available bytes reflect one effective floor and one fixed charge");
    const std::size_t deficit = seppia::gpu::unbacked_growth_bytes(a, b, c);
    const Wide covered = static_cast<Wide>(b) + c;
    const Wide due = covered < a ? static_cast<Wide>(a) - covered : zero;
    __CPROVER_assert(deficit == due, "growth charges exactly the uncovered mapped extent");
    __CPROVER_assert((deficit <= d) == (a <= covered + d),
                     "growth fits exactly when mapped plus reclaimed plus free covers the target");
    __CPROVER_assert(deficit == 0 || covered + deficit - 1 < a,
                     "one byte below the growth charge cannot satisfy the target");
}

#include "core/admission.h"
#include "core/bump.h"
#include "core/checked.h"
#include "test_support.h"

#include <limits>

namespace {

using namespace seppia;
using namespace seppia::admission;

void test_geometry() {
    constexpr auto k_max = std::numeric_limits<std::size_t>::max();
    static_assert(checked::add(k_max, 0) == k_max);
    static_assert(checked::mul(k_max, 0) == 0);
    static_assert(checked::ceil_div(k_max, 2) == k_max / 2 + 1);
    static_assert(checked::align_up(17, 16) == 32);
    static_assert(checked::round_up(37, 36) == 72);
    SEPPIA_TEST_THROWS(checked::add(k_max, 1), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::add(-1, 0), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::mul(k_max, 2), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::mul(-1, 0), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::narrow<int>(k_max), std::overflow_error);
    SEPPIA_TEST_THROWS(checked::ceil_div(0, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(checked::align_up(0, 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(checked::align_up(8, 3), std::invalid_argument);
    SEPPIA_TEST_THROWS(checked::round_up(k_max, 2), std::overflow_error);

    auto cursor = Bump::measure();
    cursor.alloc(k_max, 1);
    SEPPIA_TEST_THROWS(cursor.alloc(1, 1), std::overflow_error);
    SEPPIA_TEST_THROWS(cursor.alloc(1, 2), std::overflow_error);
    SEPPIA_TEST_THROWS(cursor.alloc<int>(k_max, 1), std::overflow_error);
    SEPPIA_TEST_EQ(cursor.offset, k_max);
}

void test_account() {
    Account a{.free_bytes = 10, .floor_bytes = 20, .owned_bytes = 41, .cap_bytes = 44,
              .pending_owned_bytes = 2, .returned_bytes = 15};
    SEPPIA_TEST_EQ(a.check(5, 1).physical_shortfall_bytes, 0u);
    SEPPIA_TEST_EQ(a.check(6, 1).physical_shortfall_bytes, 1u);
    SEPPIA_TEST_EQ(a.check(5, 1).ownership_shortfall_bytes, 0u);
    SEPPIA_TEST_EQ(a.check(5, 2).ownership_shortfall_bytes, 1u);
    a.pending_bytes = 2;
    a.charged_bytes = 3;
    a.cap_bytes = 0;
    SEPPIA_TEST_EQ(a.check(1, 0).physical_shortfall_bytes, 1u);
    SEPPIA_TEST_EQ(a.check(0, 0).ownership_shortfall_bytes, 43u);
    a.cap_bytes.reset();
    SEPPIA_TEST_EQ(a.check(1, 100).ownership_shortfall_bytes, 0u);
    constexpr auto k_max = std::numeric_limits<std::size_t>::max();
    SEPPIA_TEST_THROWS((void)a.check(0, k_max), std::overflow_error);
    SEPPIA_TEST_THROWS((void)a.check(k_max, 0), std::overflow_error);
    a.returned_bytes = k_max;
    SEPPIA_TEST_THROWS((void)a.check(0, 0), std::overflow_error);
}

void test_scopes() {
    constexpr Limit k_gpu{{ResourceKind::device, 2}, {}};
    constexpr Limit k_uma{{ResourceKind::device, 1}, {}, true, true};
    static_assert(applies(k_gpu, {ResourceKind::device, 2}));
    static_assert(applies(k_gpu, {ResourceKind::process, 2}));
    static_assert(!applies(k_gpu, {ResourceKind::process, 1}));
    static_assert(!applies(k_gpu, {ResourceKind::ram, 0}));
    static_assert(applies(k_uma, {ResourceKind::ram, 0}));
    static_assert(applies(k_uma, {ResourceKind::cgroup, 0}));
    static_assert(applies(k_uma, {ResourceKind::commit, 0}));
    static_assert(!applies(k_uma, {ResourceKind::pin, 0}));
    static_assert(!applies(k_uma, {ResourceKind::device, 2}));
}

}  // namespace

int main() {
    return seppia::test::run("core_admission", [] {
        test_geometry();
        test_account();
        test_scopes();
    });
}

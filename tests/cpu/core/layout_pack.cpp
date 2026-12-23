#include "core/bump.h"
#include "core/layout.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <vector>

namespace {

using namespace seppia;

void test_bump() {
    Bump m = Bump::measure();
    SEPPIA_TEST_CHECK(m.alloc<float>(100) == nullptr);
    Bump b1 = m.fork();
    SEPPIA_TEST_CHECK(b1.alloc<float>(200) == nullptr);
    Bump b2 = m.fork();
    SEPPIA_TEST_CHECK(b2.alloc<float>(500) == nullptr);
    m.take_max(b1);
    m.take_max(b2);
    const std::size_t peak = m.used_bytes(256);
    SEPPIA_TEST_EQ(peak, std::size_t{512 + 2048});

    std::vector<std::byte> storage(peak);
    Bump live = Bump::over(storage.data(), storage.size());
    SEPPIA_TEST_EQ(live.limit_bytes(), peak);
    float* p0 = live.alloc<float>(100);
    SEPPIA_TEST_CHECK(p0 != nullptr);
    Bump lb1 = live.fork();
    float* p1 = lb1.alloc<float>(200);
    Bump lb2 = live.fork();
    float* p2 = lb2.alloc<float>(500);
    SEPPIA_TEST_EQ(p1, p2);
    live.take_max(lb1);
    live.take_max(lb2);
    SEPPIA_TEST_EQ(live.used_bytes(256), peak);

    SEPPIA_TEST_THROWS(live.alloc<std::byte>(1), std::runtime_error);
    SEPPIA_TEST_THROWS(Bump::over(nullptr, 64), std::invalid_argument);
    SEPPIA_TEST_THROWS(m.alloc<float>(4, 3), std::invalid_argument);
}

void test_allocation_boundaries() {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    const auto expected = [](std::size_t start, std::size_t align, std::size_t bytes)
        -> std::optional<std::size_t> {
        const auto capacity = max - start;
        const auto pad = (align - start % align) % align;
        if (pad > capacity || bytes > capacity - pad) return std::nullopt;
        return start + pad + bytes;
    };
    const auto observed = [](auto&& call) -> std::optional<std::size_t> {
        try {
            return call();
        } catch (const std::overflow_error&) {
            return std::nullopt;
        }
    };
    std::size_t checks = 0;
    std::size_t wrong_alignment = 0;
    std::size_t wrong_extent = 0;
    std::size_t wrong_pack = 0;
    std::size_t wrong_reuse = 0;
    for (unsigned bit = 0; bit < std::numeric_limits<std::size_t>::digits; ++bit) {
        const auto align = std::size_t{1} << bit;
        const auto last = max / align * align;
        for (const auto start : std::array<std::size_t, 9>{
                 0, 1, align - 1, align, last - 1, last, last + (align > 1), max - 1, max}) {
            Bump m = Bump::measure();
            m.offset = start;
            if (observed([&] { return m.used_bytes(align); }) != expected(start, align, 0)) {
                ++wrong_alignment;
            }
            for (const auto bytes : std::array<std::size_t, 8>{
                     0, 1, 2, align - 1, align, max - start, max - 1, max}) {
                const auto end = expected(start, align, bytes);
                auto branch = m.fork();
                const auto got = observed([&] {
                    branch.alloc(bytes, align);
                    return branch.offset;
                });
                if (got != end || branch.offset != end.value_or(start)) ++wrong_extent;
                const auto first = std::max(start, bytes);
                const auto second = std::min(start, bytes);
                std::array<layout::Slot, 2> slots{
                    {{.bytes = first, .birth = 0, .death = 1},
                     {.bytes = second, .birth = 1, .death = 2, .align_bytes = align}}};
                const auto packed = observed([&] { return layout::pack_slots(slots).total_bytes; });
                const auto want = second == 0 ? std::optional(first) : expected(first, align, second);
                if (packed != want) ++wrong_pack;
                slots[1].birth = 2;
                const auto reused = observed([&] { return layout::pack_slots(slots).total_bytes; });
                if (reused != first) ++wrong_reuse;
                checks += 3;
            }
            ++checks;
        }
    }
    std::printf("allocation boundary checks=%zu mismatches alignment=%zu extent=%zu "
                "live_overlap=%zu disjoint_reuse=%zu\n",
                checks, wrong_alignment, wrong_extent, wrong_pack, wrong_reuse);
    SEPPIA_TEST_EQ(wrong_alignment + wrong_extent + wrong_pack + wrong_reuse, 0u);
}

void test_extent_limits() {
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    Bump m = Bump::measure();
    SEPPIA_TEST_THROWS(m.used_bytes(0), std::invalid_argument);
    SEPPIA_TEST_THROWS(m.used_bytes(3), std::invalid_argument);
    SEPPIA_TEST_THROWS(m.alloc<uint64_t>(k_max / sizeof(uint64_t) + 1), std::overflow_error);
    SEPPIA_TEST_EQ(m.offset, std::size_t{0});

    for (std::size_t align = 1; align != 0; align <<= 1) {
        const std::size_t last = k_max - (align - 1);
        m = Bump::measure();
        m.alloc(last - 1, 1);
        SEPPIA_TEST_EQ(m.used_bytes(align), align == 1 ? last - 1 : last);
        m.alloc(1, 1);
        SEPPIA_TEST_EQ(m.used_bytes(align), last);
        SEPPIA_TEST_THROWS(m.alloc(align, align), std::overflow_error);
        SEPPIA_TEST_EQ(m.offset, last);
        if (align == 1) continue;
        m.alloc(1, 1);
        SEPPIA_TEST_THROWS(m.used_bytes(align), std::overflow_error);
        SEPPIA_TEST_THROWS(m.alloc(0, align), std::overflow_error);
        SEPPIA_TEST_EQ(m.offset, last + 1);
    }

    std::array<layout::Slot, 2> slots{{{.bytes = k_max - 255}, {.bytes = 255}}};
    SEPPIA_TEST_EQ(layout::pack_slots(slots).total_bytes, k_max);
    slots[1].bytes = 256;
    SEPPIA_TEST_THROWS(layout::pack_slots(slots), std::overflow_error);
    ++slots[0].bytes;
    SEPPIA_TEST_THROWS(layout::pack_slots(slots), std::overflow_error);
    slots[1].birth = slots[1].death = 1;
    SEPPIA_TEST_EQ(layout::pack_slots(slots).total_bytes, k_max - 254);
}

void verify_no_overlap(std::span<const layout::Slot> slots, const layout::Placement& p,
                       std::size_t default_align) {
    SEPPIA_TEST_EQ(p.offsets.size(), slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].bytes == 0) continue;
        const std::size_t align = slots[i].align_bytes ? slots[i].align_bytes : default_align;
        SEPPIA_TEST_EQ(p.offsets[i] % align, std::size_t{0});
        SEPPIA_TEST_CHECK(p.offsets[i] + slots[i].bytes <= p.total_bytes);
        for (std::size_t j = i + 1; j < slots.size(); ++j) {
            if (slots[j].bytes == 0) continue;
            const bool time_overlap = slots[i].birth <= slots[j].death &&
                                      slots[j].birth <= slots[i].death;
            if (!time_overlap) continue;
            const std::size_t a0 = p.offsets[i];
            const std::size_t a1 = a0 + slots[i].bytes;
            const std::size_t b0 = p.offsets[j];
            const std::size_t b1 = b0 + slots[j].bytes;
            SEPPIA_TEST_CHECK(a1 <= b0 || b1 <= a0);
        }
    }
}

void test_pack_slots_reuse_and_persistent_counters() {
    constexpr int k_inf = std::numeric_limits<int>::max();

    const std::vector<layout::Slot> slots = {
        {.bytes = 4096, .birth = 0, .death = 1, .align_bytes = 256},
        {.bytes = 4096, .birth = 2, .death = 3, .align_bytes = 256},
        {.bytes = 128, .birth = 0, .death = k_inf, .align_bytes = 256},
        {.bytes = 64, .birth = 0, .death = k_inf, .align_bytes = 512},
        {.bytes = 1024, .birth = 1, .death = 2, .align_bytes = 0},
        {.bytes = 0, .birth = 0, .death = k_inf, .align_bytes = 0},
    };

    const layout::Placement p = layout::pack_slots(slots, 256);
    verify_no_overlap(slots, p, 256);

    SEPPIA_TEST_EQ(p.offsets[0], std::size_t{0});
    SEPPIA_TEST_EQ(p.offsets[1], std::size_t{0});
    SEPPIA_TEST_CHECK(p.offsets[4] >= 4096);
    SEPPIA_TEST_CHECK(p.offsets[2] >= 5120);
    SEPPIA_TEST_CHECK(p.offsets[3] >= 5120);
    SEPPIA_TEST_EQ(p.offsets[3] % 512, std::size_t{0});
    SEPPIA_TEST_CHECK(p.total_bytes < 7000);
}

void test_pack_slots_validation() {
    const layout::Slot bad_life{.bytes = 64, .birth = 5, .death = 2, .align_bytes = 0};
    SEPPIA_TEST_THROWS(layout::pack_slots(std::span(&bad_life, 1), 256), std::invalid_argument);

    const layout::Slot bad_align{.bytes = 64, .birth = 0, .death = 1, .align_bytes = 12};
    SEPPIA_TEST_THROWS(layout::pack_slots(std::span(&bad_align, 1), 256), std::invalid_argument);

    const layout::Slot ok{.bytes = 64, .birth = 0, .death = 1, .align_bytes = 0};
    SEPPIA_TEST_THROWS(layout::pack_slots(std::span(&ok, 1), 0), std::invalid_argument);
    SEPPIA_TEST_THROWS(layout::pack_slots(std::span(&ok, 1), 300), std::invalid_argument);
}

}  // namespace

int main() {
    return seppia::test::run("core_layout_pack", [] {
        test_bump();
        test_allocation_boundaries();
        test_extent_limits();
        test_pack_slots_reuse_and_persistent_counters();
        test_pack_slots_validation();
    });
}

#include "vision/image.h"
#include "test_support.h"

#include <cstdio>
#include <limits>

namespace {

using namespace seppia::vision;

void expect_grid(const GridSpec& spec, int h, int w, GridDims expected) {
    const auto actual = spec.dims(h, w);
    if (actual == expected) return;
    std::fprintf(stderr, "%dx%d tile=%d min_pixels=%d max_tokens=%d max_side=%d\n",
                 h, w, spec.tile_px, spec.min_pixels, spec.max_tokens, spec.max_side_px);
    SEPPIA_TEST_EQ(actual.rows, expected.rows);
    SEPPIA_TEST_EQ(actual.cols, expected.cols);
    SEPPIA_TEST_EQ(actual.tokens, expected.tokens);
}

void test_smart_resize() {
    constexpr GridSpec k_spec{.tile_px = 28, .min_pixels = 784,
                              .resize_policy = ResizePolicy::smart_resize_deferred};
    static_assert(k_spec.dims(2160, 3840) == GridDims{48, 85, 4080});
    expect_grid(k_spec, 1440, 2560, {48, 85, 4080});
    expect_grid(k_spec, 2560, 1440, {85, 48, 4080});
    expect_grid(k_spec, 1439, 2560, {47, 85, 3995});
    expect_grid(k_spec, 1441, 2560, {48, 85, 4080});
    expect_grid(k_spec, 1440, 2559, {48, 85, 4080});
    expect_grid(k_spec, 1440, 2561, {47, 85, 3995});
    expect_grid(k_spec, 1080, 1920, {39, 69, 2691});
    expect_grid(k_spec, 1, 1, {1, 1, 1});
    expect_grid(k_spec, 42, 70, {2, 2, 4});
    expect_grid(k_spec, 41, 71, {1, 3, 3});
    expect_grid(k_spec, 1, 16384, {1, 585, 585});
    SEPPIA_TEST_CHECK(fit(1440, 2560, k_spec) == std::pair{1440, 2560});

    auto narrow = k_spec;
    narrow.max_tokens = 32;
    expect_grid(narrow, 28, 1024, {1, 32, 32});
    SEPPIA_TEST_CHECK(fit(28, 1024, narrow) == std::pair{28, 1024});
    narrow.max_tokens = 4;
    narrow.min_pixels = 4 * 784;
    expect_grid(narrow, 42, 70, {2, 2, 4});

    auto enlarged = k_spec;
    enlarged.min_pixels = 78400;
    expect_grid(enlarged, 53, 53, {10, 10, 100});
    expect_grid(enlarged, 53, 54, {10, 11, 110});
    expect_grid(enlarged, 54, 53, {11, 10, 110});
}

void test_exact_boundaries() {
    int cases = 0;
    for (int tile : {14, 27, 28, 32, 40, 42}) {
        GridSpec spec{.tile_px = tile, .resize_policy = ResizePolicy::smart_resize_deferred};
        for (int r = 2; r <= 65; ++r) {
            for (int c = 2; c <= 65; ++c) {
                for (int delta : {-1, 0, 1}) {
                    spec.min_pixels = tile * tile;
                    spec.max_tokens = r * c + delta;
                    const int down_rows = r - (delta < 0);
                    const int down_cols = c - (delta < 0);
                    for (int scale = 2 * tile + 1; scale <= 2 * tile + 64; ++scale) {
                        expect_grid(spec, r * scale, c * scale,
                                    {down_rows, down_cols, down_rows * down_cols});
                        ++cases;
                    }
                    spec.min_pixels = r * c * tile * tile + delta;
                    spec.max_tokens = 4 * r * c;
                    const int up_rows = r + (delta > 0);
                    const int up_cols = c + (delta > 0);
                    for (int scale = 1; scale <= tile / 2; ++scale) {
                        expect_grid(spec, r * scale, c * scale, {up_rows, up_cols, up_rows * up_cols});
                        ++cases;
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(cases, 5'836'800);
}

void test_side_limit() {
    constexpr GridSpec k_spec{.tile_px = 28, .row_extra_tokens = 1, .image_extra_tokens = 1,
                              .max_tokens = 225, .max_side_px = 1540,
                              .resize_policy = ResizePolicy::max_side_deferred_f32};
    expect_grid(k_spec, 314, 4312, {4, 55, 225});
    expect_grid(k_spec, 315, 4312, {4, 55, 225});
    SEPPIA_TEST_CHECK(fit(315, 4312, k_spec) == std::pair{315, 4312});
    expect_grid(k_spec, 316, 4312, {5, 55, 281});
    expect_grid(k_spec, 4312, 315, {55, 4, 276});
    expect_grid(k_spec, 1, 16384, {1, 55, 57});
    expect_grid(k_spec, 28, 29, {1, 2, 4});
    constexpr GridSpec k_odd{.tile_px = 13, .max_side_px = 1001,
                             .resize_policy = ResizePolicy::max_side_deferred_f32};
    expect_grid(k_odd, 255, 4862, {4, 77, 308});
    expect_grid(k_odd, 27, 2002, {2, 77, 154});
}

void test_limits() {
    constexpr int k_max = std::numeric_limits<int>::max();
    constexpr GridSpec k_unit{.tile_px = 1};
    expect_grid(k_unit, -1, 2, {});
    expect_grid(k_unit, 2, 0, {});
    expect_grid(k_unit, 1, k_max, {1, k_max, k_max});
    expect_grid(k_unit, k_max, 2, {});
    SEPPIA_TEST_EQ(tokens(k_max, 2, 1), 0);
    SEPPIA_TEST_THROWS((void)fit(k_max, 2, k_unit), Error);
    expect_grid({.row_extra_tokens = -1}, 100, 100, {});
    expect_grid({.image_extra_tokens = -1}, 100, 100, {});
    expect_grid({.tile_px = k_max}, k_max, k_max, {1, 1, 1});
    SEPPIA_TEST_EQ(tokens(k_max, k_max, k_max), 1);
    expect_grid({.tile_px = 1, .row_extra_tokens = 1}, 1, k_max, {});
    expect_grid({.tile_px = 1, .image_extra_tokens = 1}, k_max, 1, {});
    constexpr GridSpec k_large{.tile_px = k_max, .max_tokens = k_max,
                               .resize_policy = ResizePolicy::smart_resize_deferred};
    expect_grid(k_large, k_max, k_max, {1, 1, 1});
    constexpr GridSpec k_smart{.tile_px = 1, .max_tokens = k_max,
                               .resize_policy = ResizePolicy::smart_resize_deferred};
    expect_grid(k_smart, k_max, k_max, {46340, 46340, 2'147'395'600});

    constexpr GridSpec k_extreme{.tile_px = 32, .max_tokens = 256,
                                 .resize_policy = ResizePolicy::smart_resize_deferred};
    const GridDims tall = k_extreme.dims(1, 16384);
    SEPPIA_TEST_CHECK(tall.rows > 0 && tall.cols > 0);
    SEPPIA_TEST_CHECK(tall.tokens <= k_extreme.max_tokens);
    const GridDims wide = k_extreme.dims(16384, 1);
    SEPPIA_TEST_CHECK(wide.rows > 0 && wide.cols > 0);
    SEPPIA_TEST_CHECK(wide.tokens <= k_extreme.max_tokens);
}

}  // namespace

int main() {
    return seppia::test::run("image_grid", [] {
        test_smart_resize();
        test_exact_boundaries();
        test_side_limit();
        test_limits();
    });
}

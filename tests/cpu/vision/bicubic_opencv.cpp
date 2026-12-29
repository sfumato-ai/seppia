#include "vision/image.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace {

using namespace seppia;

double cubic_w_neg075(double x) noexcept {
    x = std::fabs(x);
    if (x < 1.0) return ((1.25 * x - 2.25) * x) * x + 1.0;
    if (x < 2.0) return ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0;
    return 0.0;
}

std::vector<float> ref_bicubic_opencv(const std::vector<uint8_t>& rgb, int src_h, int src_w,
                                      int dst_h, int dst_w) {
    std::vector<float> out(static_cast<std::size_t>(dst_h) * static_cast<std::size_t>(dst_w) * 3u);
    const double sy = static_cast<double>(src_h) / static_cast<double>(dst_h);
    const double sx = static_cast<double>(src_w) / static_cast<double>(dst_w);
    for (int dy = 0; dy < dst_h; ++dy) {
        const double fy = (dy + 0.5) * sy - 0.5;
        const int iy = static_cast<int>(std::floor(fy));
        double wy[4];
        double wy_sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            wy[k] = cubic_w_neg075(fy - (iy - 1 + k));
            wy_sum += wy[k];
        }
        for (int k = 0; k < 4; ++k) wy[k] /= wy_sum;

        for (int dx = 0; dx < dst_w; ++dx) {
            const double fx = (dx + 0.5) * sx - 0.5;
            const int ix = static_cast<int>(std::floor(fx));
            double wx[4];
            double wx_sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                wx[k] = cubic_w_neg075(fx - (ix - 1 + k));
                wx_sum += wx[k];
            }
            for (int k = 0; k < 4; ++k) wx[k] /= wx_sum;

            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int ky = 0; ky < 4; ++ky) {
                    const int sy_i = std::clamp(iy - 1 + ky, 0, src_h - 1);
                    double row = 0.0;
                    for (int kx = 0; kx < 4; ++kx) {
                        const int sx_i = std::clamp(ix - 1 + kx, 0, src_w - 1);
                        const std::size_t idx =
                            (static_cast<std::size_t>(sy_i) * src_w + sx_i) * 3u + c;
                        row += wx[kx] * (static_cast<double>(rgb[idx]) / 255.0);
                    }
                    acc += wy[ky] * row;
                }
                out[(static_cast<std::size_t>(dy) * dst_w + dx) * 3u + c] =
                    static_cast<float>(std::clamp(acc, 0.0, 1.0));
            }
        }
    }
    return out;
}

void test_bicubic_opencv_exactness() {
    const int src_h = 17;
    const int src_w = 23;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(src_h) * src_w * 3u);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }

    for (const auto& [dh, dw] : std::vector<std::pair<int, int>>{
             {17, 23}, {17, 46}, {34, 23}, {28, 28}, {14, 28}, {56, 42}}) {
        const std::vector<float> got = vision::resize_bicubic_opencv(rgb, src_h, src_w, dh, dw);
        const std::vector<float> ref = ref_bicubic_opencv(rgb, src_h, src_w, dh, dw);
        SEPPIA_TEST_EQ(got.size(), ref.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            SEPPIA_TEST_NEAR(got[i], ref[i], 1e-4f);
        }
    }
}

void test_grid_spec_max_side_deferred() {
    vision::GridSpec gs{};
    gs.tile_px = 28;
    gs.row_extra_tokens = 1;
    gs.max_side_px = 1540;
    gs.max_tokens = 3080;
    gs.resize_policy = vision::ResizePolicy::max_side_deferred_f32;

    SEPPIA_TEST_EQ(gs.tokens(100, 200), 4 * (8 + 1));
    SEPPIA_TEST_EQ(gs.tokens(3080, 1540), 55 * (28 + 1));
    SEPPIA_TEST_EQ(gs.tokens(1540, 1540), 55 * (55 + 1));
    vision::GridSpec smart{};
    smart.tile_px = 2;
    smart.max_tokens = 1000000;
    smart.resize_policy = vision::ResizePolicy::smart_resize_deferred;
    SEPPIA_TEST_EQ(smart.dims(5, 7).rows, 2);
    SEPPIA_TEST_EQ(smart.dims(5, 7).cols, 4);
    SEPPIA_TEST_EQ(smart.dims(1537, 1539).rows, 768);
    SEPPIA_TEST_EQ(smart.dims(1537, 1539).cols, 770);
}

void test_v26_extreme_aspect_bicubic_and_exotic_headers() {
    for (const auto& [sh, sw, dh, dw] : std::vector<std::array<int, 4>>{
             {1, 1, 1, 1},
             {1, 1, 28, 28},
             {1, 4000, 28, 28},
             {4000, 1, 28, 28},
             {28, 28, 1, 1},
         }) {
        std::vector<uint8_t> rgb(static_cast<std::size_t>(sh) * static_cast<std::size_t>(sw) * 3u,
                                 128u);
        const std::vector<float> out = vision::resize_bicubic_opencv(rgb, sh, sw, dh, dw);
        SEPPIA_TEST_EQ(out.size(),
                       static_cast<std::size_t>(dh) * static_cast<std::size_t>(dw) * 3u);
        for (float v : out) {
            SEPPIA_TEST_CHECK(std::isfinite(v) && v >= 0.0f && v <= 1.0f);
        }
    }

    {
        std::vector<uint8_t> bmp(54 + 4 * 2, 0u);
        bmp[0] = 'B';
        bmp[1] = 'M';
        const uint32_t fsz = static_cast<uint32_t>(bmp.size());
        bmp[2] = static_cast<uint8_t>(fsz & 0xFFu);
        bmp[10] = 54;
        bmp[14] = 40;
        bmp[18] = 1;
        const int32_t neg_h = -2;
        bmp[22] = static_cast<uint8_t>(neg_h & 0xFF);
        bmp[23] = static_cast<uint8_t>((neg_h >> 8) & 0xFF);
        bmp[24] = static_cast<uint8_t>((neg_h >> 16) & 0xFF);
        bmp[25] = static_cast<uint8_t>((neg_h >> 24) & 0xFF);
        bmp[26] = 1;
        bmp[28] = 24;
        bmp[54] = 10;
        bmp[55] = 20;
        bmp[56] = 30;
        bmp[58] = 40;
        bmp[59] = 50;
        bmp[60] = 60;
        const auto dec = vision::decode(bmp, vision::Limits{});
        SEPPIA_TEST_EQ(dec.width_px, 1);
        SEPPIA_TEST_EQ(dec.height_px, 2);
        SEPPIA_TEST_EQ(dec.rgb.size(), std::size_t{6});
        SEPPIA_TEST_EQ(dec.rgb[0], std::uint8_t{30});
        SEPPIA_TEST_EQ(dec.rgb[1], std::uint8_t{20});
        SEPPIA_TEST_EQ(dec.rgb[2], std::uint8_t{10});
        SEPPIA_TEST_EQ(dec.rgb[3], std::uint8_t{60});
        SEPPIA_TEST_EQ(dec.rgb[4], std::uint8_t{50});
        SEPPIA_TEST_EQ(dec.rgb[5], std::uint8_t{40});

        const int32_t min_h = std::numeric_limits<int32_t>::min();
        bmp[22] = static_cast<uint8_t>(min_h & 0xFF);
        bmp[23] = static_cast<uint8_t>((min_h >> 8) & 0xFF);
        bmp[24] = static_cast<uint8_t>((min_h >> 16) & 0xFF);
        bmp[25] = static_cast<uint8_t>((min_h >> 24) & 0xFF);
        SEPPIA_TEST_THROWS((void)vision::decode(bmp, vision::Limits{}), vision::Error);
    }

    {
        const std::array<uint8_t, 33> bomb_png = {
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
            0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        };
        SEPPIA_TEST_THROWS((void)vision::decode(bomb_png, vision::Limits{}), std::exception);
    }
}

}  // namespace

int main() {
    return seppia::test::run("image_bicubic_opencv", [] {
        test_bicubic_opencv_exactness();
        test_grid_spec_max_side_deferred();
        test_v26_extreme_aspect_bicubic_and_exotic_headers();
    });
}

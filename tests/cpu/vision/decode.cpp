#include "core/url.h"
#include "vision/image.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace vision = seppia::vision;

fs::path find_fixtures_dir() { return seppia::test::golden_path("vision/fixtures"); }

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    SEPPIA_TEST_CHECK(in.good());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string to_base64(const std::vector<std::uint8_t>& bytes) {
    static constexpr char k_alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    std::size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const unsigned v = (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1]) << 8) | unsigned(bytes[i + 2]);
        out += {k_alphabet[v >> 18], k_alphabet[(v >> 12) & 63], k_alphabet[(v >> 6) & 63], k_alphabet[v & 63]};
    }
    if (i + 1 == bytes.size()) {
        const unsigned v = unsigned(bytes[i]) << 16;
        out += {k_alphabet[v >> 18], k_alphabet[(v >> 12) & 63], '=', '='};
    } else if (i + 2 == bytes.size()) {
        const unsigned v = (unsigned(bytes[i]) << 16) | (unsigned(bytes[i + 1]) << 8);
        out += {k_alphabet[v >> 18], k_alphabet[(v >> 12) & 63], k_alphabet[(v >> 6) & 63], '='};
    }
    return out;
}

std::vector<std::uint8_t> png_header(std::uint32_t width, std::uint32_t height) {
    std::vector<std::uint8_t> b = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0, 0, 0, 13, 'I', 'H', 'D', 'R'};
    for (const std::uint32_t v : {width, height}) {
        for (int s = 24; s >= 0; s -= 8) b.push_back(std::uint8_t(v >> s));
    }
    b.insert(b.end(), {8, 2, 0, 0, 0, 0, 0, 0, 0});
    return b;
}

void test_base64() {
    SEPPIA_TEST_EQ(vision::decode_base64(""), "");
    SEPPIA_TEST_EQ(vision::decode_base64("Zg=="), "f");
    SEPPIA_TEST_EQ(vision::decode_base64("Zm8="), "fo");
    SEPPIA_TEST_EQ(vision::decode_base64("Zm9v"), "foo");
    SEPPIA_TEST_EQ(vision::decode_base64("Zm9vYmFy"), "foobar");
    SEPPIA_TEST_EQ(vision::decode_base64("Zg"), "f");
    SEPPIA_TEST_EQ(vision::decode_base64("Zm9v\r\nYm Fy\t"), "foobar");
    SEPPIA_TEST_EQ(vision::decode_base64("+/8="), std::string("\xfb\xff", 2));
    SEPPIA_TEST_THROWS((void)vision::decode_base64("Z"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_base64("Zm9v!"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_base64("Zg==Zg"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_base64("Zm-_"), vision::Error);

    std::vector<std::uint8_t> all(256);
    for (int i = 0; i < 256; ++i) all[std::size_t(i)] = std::uint8_t(i);
    const std::string round = vision::decode_base64(to_base64(all));
    SEPPIA_TEST_EQ(round.size(), std::size_t{256});
    SEPPIA_TEST_CHECK(std::memcmp(round.data(), all.data(), 256) == 0);
}

void test_data_uri(const fs::path& fixtures) {
    const std::string png = to_base64(read_bytes(fixtures / "solid_red_40x40.png"));
    const vision::Image ok = vision::decode_data_uri("data:image/png;base64," + png);
    SEPPIA_TEST_EQ(ok.width_px, 40);
    SEPPIA_TEST_EQ(ok.height_px, 40);
    SEPPIA_TEST_EQ(ok.tokens(), 1);
    SEPPIA_TEST_EQ(vision::decode_data_uri("DATA:image/jpeg;BASE64," + png).hash, ok.hash);
    SEPPIA_TEST_EQ(vision::decode_data_uri("data:;base64," + png).hash, ok.hash);
    SEPPIA_TEST_THROWS((void)vision::decode_data_uri("https://example.com/a.png"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_data_uri("x"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_data_uri("data:image/png;base64"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_data_uri("data:image/png," + png), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_data_uri("data:image/png;base64,"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_data_uri("data:image/png;base64,AAAAAAAA"), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode_data_uri("data:image/png;base64," + png.substr(0, 60)), vision::Error);
}

void test_limits(const fs::path& fixtures) {
    SEPPIA_TEST_THROWS((void)vision::decode(png_header(16000, 16000)), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode(png_header(100000, 100000)), vision::Error);
    const std::vector<std::uint8_t> red = read_bytes(fixtures / "solid_red_40x40.png");
    vision::Limits small;
    small.max_pixels = 1000;
    SEPPIA_TEST_THROWS((void)vision::decode(red, small), vision::Error);
    small = {};
    small.max_side_px = 39;
    SEPPIA_TEST_THROWS((void)vision::decode(red, small), vision::Error);
    small = {};
    small.grid.image_extra_tokens = std::numeric_limits<int>::max();
    SEPPIA_TEST_THROWS((void)vision::decode(red, small), vision::Error);
    small = {};
    small.grid.tile_px = std::numeric_limits<int>::max();
    small.grid.row_extra_tokens = small.max_tokens;
    SEPPIA_TEST_THROWS((void)vision::decode(red, small), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode({}), vision::Error);
}

void test_fit() {
    SEPPIA_TEST_EQ(vision::tokens(40, 40, 40), 1);
    SEPPIA_TEST_EQ(vision::tokens(41, 40, 40), 2);
    SEPPIA_TEST_EQ(vision::tokens(1, 1, 40), 1);
    SEPPIA_TEST_EQ(vision::tokens(4096, 4096, 40), vision::k_max_tokens);
    SEPPIA_TEST_CHECK((vision::fit(100, 60, 4096, 40) == std::pair{100, 60}));

    const int sizes[][2] = {{3840, 2160}, {2160, 3840}, {4096, 4096}, {16384, 40},
                              {40, 16384},  {5000, 3},    {8000, 6000}};
    for (const auto& s : sizes) {
        for (const int max : {1, 16, 256, 1024, 4096}) {
            const auto [h, w] = vision::fit(s[0], s[1], max, 40);
            if (vision::tokens(s[0], s[1], 40) <= max) {
                SEPPIA_TEST_EQ(h, s[0]);
                SEPPIA_TEST_EQ(w, s[1]);
                continue;
            }
            SEPPIA_TEST_CHECK(h >= 1 && w >= 1 && h <= s[0] && w <= s[1]);
            SEPPIA_TEST_CHECK(vision::tokens(h, w, 40) <= max);
            if (max >= 256 && std::min(s[0], s[1]) >= 2000) {
                SEPPIA_TEST_CHECK(vision::tokens(h, w, 40) * 10 >= max * 9);
                SEPPIA_TEST_CHECK(std::abs(double(h) / w - double(s[0]) / s[1]) < 0.01 * double(s[0]) / s[1]);
            }
        }
    }
}

void test_reduce(const fs::path& fixtures) {
    const std::vector<std::uint8_t> src = {0,  0,  0,  10, 20, 30, 100, 100, 100, 200, 200, 200,
                                             20, 20, 20, 30, 40, 50, 100, 100, 100, 0,   0,   0};
    const std::vector<std::uint8_t> out = vision::reduce(src, 2, 4, 1, 2);
    SEPPIA_TEST_CHECK((out == std::vector<std::uint8_t>{15, 20, 25, 100, 100, 100}));

    const std::vector<std::uint8_t> flat(std::size_t(97) * 131 * 3, 177);
    const std::vector<std::uint8_t> small = vision::reduce(flat, 97, 131, 31, 50);
    SEPPIA_TEST_EQ(small.size(), std::size_t(31) * 50 * 3);
    SEPPIA_TEST_CHECK(std::all_of(small.begin(), small.end(), [](std::uint8_t v) { return v == 177; }));

    const std::vector<std::uint8_t> row = {0, 0, 0, 90, 90, 90, 255, 255, 255};
    SEPPIA_TEST_CHECK((vision::reduce(row, 1, 3, 1, 2) == std::vector<std::uint8_t>{30, 30, 30, 200, 200, 200}));

    const std::vector<std::uint8_t> medium = read_bytes(fixtures / "medium_720x680.png");
    vision::Limits limits;
    limits.max_tokens = 64;
    const vision::Image reduced = vision::decode(medium, limits);
    SEPPIA_TEST_EQ(reduced.source_width_px, 720);
    SEPPIA_TEST_EQ(reduced.source_height_px, 680);
    SEPPIA_TEST_CHECK(reduced.tokens() <= 64 && reduced.tokens() >= 56 && reduced.width_px < 720);
    SEPPIA_TEST_EQ(reduced.rgb.size(), std::size_t(reduced.width_px) * reduced.height_px * 3);

    const vision::Image whole = vision::decode(medium);
    SEPPIA_TEST_EQ(whole.width_px, 720);
    SEPPIA_TEST_EQ(whole.height_px, 680);
    SEPPIA_TEST_EQ(whole.tokens(), 17 * 18);
    SEPPIA_TEST_CHECK(whole.hash != reduced.hash);
}

void test_fixtures(const fs::path& fixtures) {
    struct ExpectedFixture {
        const char* name;
        int width_px;
        int height_px;
    };
    const ExpectedFixture expected[] = {
          {"solid_red_40x40.png", 40, 40},
          {"solid_blue_40x40.png", 40, 40},
          {"grad_100x60.png", 100, 60},
          {"la_48x48.png", 48, 48},
          {"rgba_64x64.png", 64, 64},
          {"palette_trns_56x44.png", 56, 44},
          {"palette_80x40.gif", 80, 40},
          {"photo_160x120.jpg", 160, 120},
          {"noise_200x120.png", 200, 120},
          {"text_inkling42_320x80.png", 320, 80},
          {"strip_40x1240.png", 40, 1240},
          {"medium_720x680.png", 720, 680},
          {"big_1720x1720.png", 1720, 1720},
          {"lossy_160x120.webp", 160, 120},
          {"lossless_alpha_72x56.webp", 72, 56},
          {"animated_80x80.webp", 80, 80},
    };
    for (const auto& f : expected) {
        const vision::Image img = vision::decode(read_bytes(fixtures / f.name));
        SEPPIA_TEST_EQ(img.width_px, f.width_px);
        SEPPIA_TEST_EQ(img.height_px, f.height_px);
        SEPPIA_TEST_EQ(img.rgb.size(), std::size_t(f.width_px) * f.height_px * 3);
        SEPPIA_TEST_EQ(img.tokens(), vision::tokens(f.height_px, f.width_px, 40));
    }

    const vision::Image red = vision::decode(read_bytes(fixtures / "solid_red_40x40.png"));
    const vision::Image blue = vision::decode(read_bytes(fixtures / "solid_blue_40x40.png"));
    SEPPIA_TEST_CHECK(red.rgb[0] > 200 && red.rgb[1] < 50 && red.rgb[2] < 50);
    SEPPIA_TEST_CHECK(blue.rgb[0] < 50 && blue.rgb[1] < 50 && blue.rgb[2] > 200);
    SEPPIA_TEST_CHECK(red.hash != blue.hash && red.hash == vision::hash_pixels(40, 40, red.rgb));

    const vision::Image alpha_webp = vision::decode(read_bytes(fixtures / "lossless_alpha_72x56.webp"));
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[0]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[1]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[2]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[8 * 3]), 153);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[8 * 3 + 1]), 153);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[8 * 3 + 2]), 153);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[16 * 3]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[24 * 3]), 153);

    const vision::Image rgba_png = vision::decode(read_bytes(fixtures / "rgba_64x64.png"));
    SEPPIA_TEST_EQ(rgba_png.width_px, 64);
    SEPPIA_TEST_EQ(rgba_png.height_px, 64);
    SEPPIA_TEST_EQ(int(rgba_png.rgb[0]), 204);
    const std::size_t png_row8 = std::size_t(8) * 64 * 3;
    const std::size_t png_row16 = std::size_t(16) * 64 * 3;
    SEPPIA_TEST_EQ(int(rgba_png.rgb[png_row8]), 153);
    SEPPIA_TEST_EQ(int(rgba_png.rgb[png_row16]), 204);

    const vision::Image lossy = vision::decode(read_bytes(fixtures / "lossy_160x120.webp"));
    SEPPIA_TEST_EQ(
        vision::decode_data_uri("data:image/png;base64," + to_base64(read_bytes(fixtures / "lossy_160x120.webp"))).hash,
        lossy.hash);

    std::vector<std::uint8_t> webp_bytes = read_bytes(fixtures / "lossy_160x120.webp");
    std::vector<std::uint8_t> cut(webp_bytes.begin(), webp_bytes.begin() + std::ptrdiff_t(webp_bytes.size() / 2));
    SEPPIA_TEST_THROWS((void)vision::decode(cut), vision::Error);
    SEPPIA_TEST_THROWS((void)vision::decode(std::vector<std::uint8_t>{'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'E', 'B', 'P'}),
                       vision::Error);

    vision::Limits small;
    small.max_side_px = 100;
    SEPPIA_TEST_THROWS((void)vision::decode(webp_bytes, small), vision::Error);
    small = {};
    small.max_tokens = 4;
    const vision::Image reduced = vision::decode(webp_bytes, small);
    SEPPIA_TEST_CHECK(reduced.tokens() <= 4 && reduced.source_width_px == 160);
}

void test_identity() {
    const std::vector<std::uint8_t> a(std::size_t(12) * 3, 7);
    std::vector<std::uint8_t> b = a;
    b[17] = 8;
    const std::uint64_t ha = vision::hash_pixels(4, 3, a);
    SEPPIA_TEST_EQ(ha, vision::hash_pixels(4, 3, a));
    SEPPIA_TEST_CHECK(ha != vision::hash_pixels(4, 3, b));
    SEPPIA_TEST_CHECK(ha != vision::hash_pixels(3, 4, a));
    SEPPIA_TEST_CHECK(ha != vision::hash_pixels(6, 2, a));

    std::set<std::int32_t> ids;
    const std::uint64_t hb = vision::hash_pixels(4, 3, b);
    for (int k = 0; k < 4096; ++k) {
        const std::int32_t id = vision::token_id(ha, k);
        SEPPIA_TEST_CHECK(id < 0);
        SEPPIA_TEST_EQ(id, vision::token_id(ha, k));
        ids.insert(id);
        SEPPIA_TEST_CHECK(id != vision::token_id(hb, k));
    }
    SEPPIA_TEST_CHECK(ids.size() >= 4095);

    SEPPIA_TEST_EQ(vision::hash_pixels(2, 1, std::vector<std::uint8_t>{1, 2, 3, 4, 5, 6}), 0x4b77e93260b6a733ull);
    SEPPIA_TEST_EQ(vision::token_id(0x0123456789abcdefull, 0), -1193066522);
}

std::vector<std::uint8_t> make_solid_rgba_png(int width_px, int height_px, std::uint8_t r,
                                              std::uint8_t g, std::uint8_t b, std::uint8_t a) {
        auto append_be32 = [](std::vector<std::uint8_t>& out, std::uint32_t v) {
            out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
            out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
        };
        auto crc32 = [](const std::uint8_t* data, std::size_t len) -> std::uint32_t {
            std::uint32_t c = 0xFFFFFFFFu;
            for (std::size_t i = 0; i < len; ++i) {
                c ^= data[i];
                for (int bit = 0; bit < 8; ++bit) {
                    c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
                }
            }
            return ~c;
        };
        auto append_chunk = [&](std::vector<std::uint8_t>& out, const char tag[4],
                                const std::vector<std::uint8_t>& payload) {
            append_be32(out, static_cast<std::uint32_t>(payload.size()));
            const std::size_t start = out.size();
            out.insert(out.end(), tag, tag + 4);
            out.insert(out.end(), payload.begin(), payload.end());
            append_be32(out, crc32(out.data() + start, out.size() - start));
        };

        std::vector<std::uint8_t> idat = {0x78u, 0x01u};
        std::uint32_t bit_buf = 0;
        int bit_count = 0;
        auto push_lsb = [&](std::uint32_t bits, int n) {
            bit_buf |= (bits << bit_count);
            bit_count += n;
            while (bit_count >= 8) {
                idat.push_back(static_cast<std::uint8_t>(bit_buf & 0xFFu));
                bit_buf >>= 8;
                bit_count -= 8;
            }
        };
        auto push_msb = [&](std::uint32_t bits, int n) {
            for (int i = n - 1; i >= 0; --i) push_lsb((bits >> i) & 1u, 1);
        };
        auto emit_lit = [&](std::uint8_t v) {
            if (v <= 143u) {
                push_msb(0x30u + v, 8);
            } else {
                push_msb(0x190u + (v - 144u), 9);
            }
        };
        auto emit_zeros = [&](int count) {
            if (count <= 0) return;
            emit_lit(0u);
            --count;
            while (count >= 258) {
                push_msb(197u, 8);
                push_msb(0u, 5);
                count -= 258;
            }
            while (count >= 9) {
                push_msb(7u, 7);
                push_msb(0u, 5);
                count -= 9;
            }
            if (count >= 3) {
                push_msb(static_cast<std::uint32_t>(count - 2), 7);
                push_msb(0u, 5);
            } else {
                while (count-- > 0) emit_lit(0u);
            }
        };

        static constexpr std::uint64_t k_mod = 65521ull;
        std::uint64_t s1 = 1ull;
        std::uint64_t s2 = 0ull;
        auto adler_byte = [&](std::uint8_t v) {
            s1 = (s1 + v) % k_mod;
            s2 = (s2 + s1) % k_mod;
        };
        auto adler_zeros = [&](int count) {
            if (count <= 0) return;
            s2 = (s2 + static_cast<std::uint64_t>(count) * s1) % k_mod;
        };

        push_lsb(1u, 1);
        push_lsb(1u, 2);

        emit_lit(1u);
        adler_byte(1u);
        for (const std::uint8_t ch : {r, g, b, a}) {
            emit_lit(ch);
            adler_byte(ch);
        }
        const int row0_zeros = (width_px - 1) * 4;
        emit_zeros(row0_zeros);
        adler_zeros(row0_zeros);

        const int row_zeros = width_px * 4;
        for (int y = 1; y < height_px; ++y) {
            emit_lit(2u);
            adler_byte(2u);
            emit_zeros(row_zeros);
            adler_zeros(row_zeros);
        }
        push_msb(0u, 7);
        if (bit_count > 0) idat.push_back(static_cast<std::uint8_t>(bit_buf & 0xFFu));
        append_be32(idat, static_cast<std::uint32_t>((s2 << 16) | s1));

        std::vector<std::uint8_t> png = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        std::vector<std::uint8_t> ihdr;
        append_be32(ihdr, static_cast<std::uint32_t>(width_px));
        append_be32(ihdr, static_cast<std::uint32_t>(height_px));
        ihdr.insert(ihdr.end(), {8u, 6u, 0u, 0u, 0u});
        append_chunk(png, "IHDR", ihdr);
        append_chunk(png, "IDAT", idat);
        append_chunk(png, "IEND", {});
        return png;
}

void test_deferred_smart_resize() {
    const auto png = make_solid_rgba_png(2560, 1440, 80, 140, 210, 255);
    vision::Limits limits{};
    limits.grid.tile_px = 28;
    limits.grid.resize_policy = vision::ResizePolicy::smart_resize_deferred;
    const auto decoded = vision::decode(png, limits);
    SEPPIA_TEST_EQ(decoded.height_px, 1440);
    SEPPIA_TEST_EQ(decoded.width_px, 2560);
    SEPPIA_TEST_CHECK(decoded.dims() == vision::GridDims{48, 85, 4080});
}

void test_max_side_deferred_f32_resize_and_limits() {

    constexpr vision::GridSpec k_deferred_grid{
        .tile_px = 28,
        .row_extra_tokens = 1,
        .image_extra_tokens = 0,
        .min_pixels = 0,
        .max_tokens = 3080,
        .max_side_px = 1540,
        .resize_policy = vision::ResizePolicy::max_side_deferred_f32,
        .alpha_bg = vision::AlphaBg::white,
    };
    constexpr vision::GridSpec k_qwen_grid{
        .tile_px = 32,
        .row_extra_tokens = 0,
        .image_extra_tokens = 0,
        .min_pixels = 0,
        .max_tokens = 4096,
        .max_side_px = 0,
        .resize_policy = vision::ResizePolicy::area_u8,
        .alpha_bg = vision::AlphaBg::checkerboard,
    };
    constexpr vision::GridSpec k_inkling_grid{
        .tile_px = 40,
        .row_extra_tokens = 0,
        .image_extra_tokens = 0,
        .min_pixels = 0,
        .max_tokens = 4096,
        .max_side_px = 0,
        .resize_policy = vision::ResizePolicy::area_u8,
        .alpha_bg = vision::AlphaBg::checkerboard,
    };
    constexpr vision::GridSpec k_deepseek_grid{
        .tile_px = 42,
        .row_extra_tokens = 1,
        .image_extra_tokens = 2,
        .min_pixels = 295936,
        .max_tokens = 1024,
        .max_side_px = 0,
        .resize_policy = vision::ResizePolicy::area_u8,
        .alpha_bg = vision::AlphaBg::checkerboard,
    };
    const std::array<vision::GridSpec, 4> all_grids = {
        k_deferred_grid, k_qwen_grid, k_inkling_grid, k_deepseek_grid};
    const std::array<int, 5> all_max_tokens = {32, 128, 512, 2048, 4096};
    const struct {
        int w;
        int h;
    } geometries[] = {
        {16, 16},     {28, 28},     {29, 29},     {33, 19},     {127, 89},
        {256, 192},   {256, 256},   {1540, 1540}, {2048, 1536}, {3840, 2160},
        {4096, 32},   {32, 4096},   {6000, 4000},
    };

    int fit_cells = 0;
    for (const vision::GridSpec& base_grid : all_grids) {
        for (const int max_tok : all_max_tokens) {
            vision::GridSpec g = base_grid;
            g.max_tokens = std::min(base_grid.max_tokens, max_tok);
            for (const auto& sz : geometries) {
                const auto [fh, fw] = vision::fit(sz.h, sz.w, g);
                SEPPIA_TEST_CHECK(fh >= 1 && fh <= sz.h);
                SEPPIA_TEST_CHECK(fw >= 1 && fw <= sz.w);
                SEPPIA_TEST_CHECK(g.tokens(fh, fw) > 0 && g.tokens(fh, fw) <= g.max_tokens);
                if (g.tokens(sz.h, sz.w) <= g.max_tokens) {
                    SEPPIA_TEST_EQ(fh, sz.h);
                    SEPPIA_TEST_EQ(fw, sz.w);
                }
                ++fit_cells;
            }
        }
    }
    SEPPIA_TEST_EQ(fit_cells, 4 * 5 * 13);

    for (const auto& sz : geometries) {
        const std::vector<std::uint8_t> png =
            make_solid_rgba_png(sz.w, sz.h, 80, 140, 210, 255);
        vision::Limits full{};
        full.grid = k_deferred_grid;
        full.max_tokens = 4096;
        const vision::Image deferred = vision::decode(png, full);
        SEPPIA_TEST_EQ(deferred.width_px, sz.w);
        SEPPIA_TEST_EQ(deferred.height_px, sz.h);
        SEPPIA_TEST_EQ(deferred.tokens(), k_deferred_grid.tokens(sz.h, sz.w));
        SEPPIA_TEST_CHECK(deferred.tokens() <= 3080);

        const bool huge = (std::int64_t(sz.w) * sz.h > 1'000'000);
        const std::vector<int> caps = huge ? std::vector<int>{512}
                                           : std::vector<int>{32, 64, 96, 128, 512, 2048};
        for (const int cap : caps) {
            for (const vision::ResizePolicy pol :
                 {vision::ResizePolicy::max_side_deferred_f32, vision::ResizePolicy::area_u8}) {
                if (huge && std::int64_t(sz.w) * sz.h > 8'000'000 &&
                    pol == vision::ResizePolicy::area_u8) {
                    continue;
                }
                vision::Limits lim = full;
                lim.grid.resize_policy = pol;
                lim.max_tokens = cap;
                const vision::Image decoded = vision::decode(png, lim);
                const int eff_cap = std::min(lim.grid.max_tokens, cap);
                SEPPIA_TEST_CHECK(decoded.tokens() > 0 && decoded.tokens() <= eff_cap);
                SEPPIA_TEST_CHECK(decoded.width_px >= 1 && decoded.width_px <= sz.w);
                SEPPIA_TEST_CHECK(decoded.height_px >= 1 && decoded.height_px <= sz.h);
                SEPPIA_TEST_EQ(decoded.rgb.size(),
                               static_cast<std::size_t>(decoded.width_px) * decoded.height_px * 3u);
                SEPPIA_TEST_EQ(lim.grid.tokens(decoded.height_px, decoded.width_px),
                               decoded.tokens());
            }
        }
    }

    const std::vector<std::uint8_t> rgba_png = make_solid_rgba_png(256, 192, 20, 40, 60, 128);
    {
        vision::Limits white_lim{};
        white_lim.grid = k_deferred_grid;
        white_lim.max_tokens = 32;
        const vision::Image white_img = vision::decode(rgba_png, white_lim);
        SEPPIA_TEST_CHECK(white_img.tokens() > 0 && white_img.tokens() <= 32);
        SEPPIA_TEST_CHECK(white_img.rgb[0] > 125 && white_img.rgb[0] < 150);

        vision::Limits chk_lim = white_lim;
        chk_lim.grid.alpha_bg = vision::AlphaBg::checkerboard;
        const vision::Image chk_img = vision::decode(rgba_png, chk_lim);
        SEPPIA_TEST_CHECK(chk_img.tokens() > 0 && chk_img.tokens() <= 32);
        SEPPIA_TEST_CHECK(chk_img.hash != white_img.hash);
    }

    const std::vector<std::uint8_t> png256 = make_solid_rgba_png(256, 256, 10, 20, 30, 255);
    vision::Limits impossible{};
    impossible.grid = k_deferred_grid;
    impossible.max_tokens = 1;
    SEPPIA_TEST_THROWS((void)vision::decode(png256, impossible), vision::Error);
}

void test_high_compression_8192x8192_png_and_webp_bombs_rejected() {
    const std::vector<std::uint8_t> png_bomb = make_solid_rgba_png(8192, 8192, 0, 0, 0, 255);
    vision::Limits defaults{};
    SEPPIA_TEST_THROWS((void)vision::decode(png_bomb, defaults), vision::Error);

    std::vector<std::uint8_t> webp_vp8x_bomb;
    auto push_bytes = [&](const char* s, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            webp_vp8x_bomb.push_back(static_cast<std::uint8_t>(s[i]));
        }
    };
    auto push_le32 = [&](std::uint32_t v) {
        webp_vp8x_bomb.push_back(static_cast<std::uint8_t>(v & 0xFFu));
        webp_vp8x_bomb.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
        webp_vp8x_bomb.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
        webp_vp8x_bomb.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
    };
    auto push_le24 = [&](std::uint32_t v) {
        webp_vp8x_bomb.push_back(static_cast<std::uint8_t>(v & 0xFFu));
        webp_vp8x_bomb.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
        webp_vp8x_bomb.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    };
    push_bytes("RIFF", 4);
    push_le32(22u);
    push_bytes("WEBP", 4);
    push_bytes("VP8X", 4);
    push_le32(10u);
    push_le32(0x12u);
    push_le24(8192u - 1u);
    push_le24(8192u - 1u);
    SEPPIA_TEST_THROWS((void)vision::decode(webp_vp8x_bomb, defaults), vision::Error);

    vision::Limits tight_bytes{};
    tight_bytes.max_pixels = 64 * 1024 * 1024;
    tight_bytes.max_decoded_bytes = 64u << 20;
    const std::vector<std::uint8_t> medium_png = make_solid_rgba_png(4096, 4096, 1, 2, 3, 255);
    SEPPIA_TEST_THROWS((void)vision::decode(medium_png, tight_bytes), vision::Error);
}

void test_f4e_png_zlib_bomb_exif_strict_base64_and_ssrf() {
    auto append_be32 = [](std::vector<std::uint8_t>& out, std::uint32_t v) {
        out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    };
    auto crc32 = [](const std::uint8_t* data, std::size_t len) -> std::uint32_t {
        std::uint32_t c = 0xFFFFFFFFu;
        for (std::size_t i = 0; i < len; ++i) {
            c ^= data[i];
            for (int bit = 0; bit < 8; ++bit) {
                c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
            }
        }
        return ~c;
    };
    auto append_chunk = [&](std::vector<std::uint8_t>& out, const char tag[4],
                            const std::vector<std::uint8_t>& payload) {
        append_be32(out, static_cast<std::uint32_t>(payload.size()));
        const std::size_t start = out.size();
        out.insert(out.end(), tag, tag + 4);
        out.insert(out.end(), payload.begin(), payload.end());
        append_be32(out, crc32(out.data() + start, out.size() - start));
    };

    {
        std::vector<std::uint8_t> idat = {0x78u, 0x01u};
        std::uint32_t bit_buf = 0;
        int bit_count = 0;
        auto push_lsb = [&](std::uint32_t bits, int n) {
            bit_buf |= (bits << bit_count);
            bit_count += n;
            while (bit_count >= 8) {
                idat.push_back(static_cast<std::uint8_t>(bit_buf & 0xFFu));
                bit_buf >>= 8;
                bit_count -= 8;
            }
        };
        auto push_msb = [&](std::uint32_t bits, int n) {
            for (int i = n - 1; i >= 0; --i) push_lsb((bits >> i) & 1u, 1);
        };
        push_lsb(1u, 1);
        push_lsb(1u, 2);
        push_msb(0x30u, 8);
        int rem = 2 * 1024 * 1024;
        while (rem >= 258) {
            push_msb(197u, 8);
            push_msb(0u, 5);
            rem -= 258;
        }
        push_msb(0u, 7);
        if (bit_count > 0) idat.push_back(static_cast<std::uint8_t>(bit_buf & 0xFFu));
        append_be32(idat, 1u);

        std::vector<std::uint8_t> bomb_png = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
        std::vector<std::uint8_t> ihdr;
        append_be32(ihdr, 1u);
        append_be32(ihdr, 1u);
        ihdr.insert(ihdr.end(), {8u, 6u, 0u, 0u, 0u});
        append_chunk(bomb_png, "IHDR", ihdr);
        append_chunk(bomb_png, "IDAT", idat);
        append_chunk(bomb_png, "IEND", {});

        vision::Limits tight{};
        tight.max_decoded_bytes = 256u << 10;
        bool hit_mem_limit = false;
        try {
            (void)vision::decode(bomb_png, tight);
        } catch (const vision::Error& e) {
            hit_mem_limit =
                std::string_view(e.what()).find("memory limit") != std::string_view::npos;
        }
        SEPPIA_TEST_CHECK(hit_mem_limit);
    }

    {
        std::vector<std::uint8_t> png = make_solid_rgba_png(4, 2, 12, 34, 56, 255);
        SEPPIA_TEST_CHECK(png.size() > 12);
        const std::vector<std::uint8_t> exif_tiff = {
            'M', 'M', 0x00u, 0x2Au, 0x00u, 0x00u, 0x00u, 0x08u,
            0x00u, 0x01u,
            0x01u, 0x12u, 0x00u, 0x03u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x06u, 0x00u, 0x00u,
            0x00u, 0x00u, 0x00u, 0x00u,
        };
        std::vector<std::uint8_t> with_exif(png.begin(), png.end() - 12);
        append_chunk(with_exif, "eXIf", exif_tiff);
        append_chunk(with_exif, "IEND", {});

        const vision::Image rotated = vision::decode(with_exif);
        SEPPIA_TEST_EQ(vision::exif_orientation(with_exif), 6);
        SEPPIA_TEST_EQ(rotated.source_width_px, 2);
        SEPPIA_TEST_EQ(rotated.source_height_px, 4);

        vision::DecodeScope outer(std::size_t{4} << 20);
        SEPPIA_TEST_CHECK(!outer.exceeded());
        {
            vision::DecodeScope inner(std::size_t{1} << 20);
            SEPPIA_TEST_CHECK(!inner.exceeded());
        }
        SEPPIA_TEST_CHECK(!outer.exceeded());
    }

    {
        SEPPIA_TEST_THROWS((void)vision::decode_base64("QQ========"), vision::Error);
        SEPPIA_TEST_THROWS((void)vision::decode_base64("="), vision::Error);
        SEPPIA_TEST_THROWS((void)vision::decode_base64("=="), vision::Error);
        SEPPIA_TEST_THROWS((void)vision::decode_base64("QQ="), vision::Error);
        SEPPIA_TEST_THROWS((void)vision::decode_base64("Zm9v=="), vision::Error);
    }

    {
        SEPPIA_TEST_CHECK(seppia::url::is_private_ip("2001:0:4136:e378:8000:63bf:3fff:fdd2"));
        SEPPIA_TEST_CHECK(seppia::url::is_private_ip("2001:2::1"));
        SEPPIA_TEST_CHECK(seppia::url::is_private_ip("2001:10::1"));
        SEPPIA_TEST_CHECK(seppia::url::is_private_ip("2001:20::1"));
        SEPPIA_TEST_CHECK(seppia::url::is_private_ip("3fff::1"));
        SEPPIA_TEST_CHECK(seppia::url::is_private_ip("5f00::1"));
        SEPPIA_TEST_CHECK(!seppia::url::is_private_ip("2606:4700:4700::1111"));
    }
}

}  // namespace

int main() {
    return seppia::test::run("image_decode", [] {
        const fs::path fixtures = find_fixtures_dir();
        SEPPIA_TEST_CHECK(fs::exists(fixtures / "solid_red_40x40.png"));
        test_base64();
        test_data_uri(fixtures);
        test_limits(fixtures);
        test_fit();
        test_reduce(fixtures);
        test_fixtures(fixtures);
        test_identity();
        test_deferred_smart_resize();
        test_max_side_deferred_f32_resize_and_limits();
        test_high_compression_8192x8192_png_and_webp_bombs_rejected();
        test_f4e_png_zlib_bomb_exif_strict_base64_and_ssrf();
    });
}

#include "image/image.h"
#include "test_support.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace image = seppia::image;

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
    SEPPIA_TEST_EQ(image::decode_base64(""), "");
    SEPPIA_TEST_EQ(image::decode_base64("Zg=="), "f");
    SEPPIA_TEST_EQ(image::decode_base64("Zm8="), "fo");
    SEPPIA_TEST_EQ(image::decode_base64("Zm9v"), "foo");
    SEPPIA_TEST_EQ(image::decode_base64("Zm9vYmFy"), "foobar");
    SEPPIA_TEST_EQ(image::decode_base64("Zg"), "f");
    SEPPIA_TEST_EQ(image::decode_base64("Zm9v\r\nYm Fy\t"), "foobar");
    SEPPIA_TEST_EQ(image::decode_base64("+/8="), std::string("\xfb\xff", 2));
    SEPPIA_TEST_THROWS((void)image::decode_base64("Z"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_base64("Zm9v!"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_base64("Zg==Zg"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_base64("Zm-_"), image::Error);

    std::vector<std::uint8_t> all(256);
    for (int i = 0; i < 256; ++i) all[std::size_t(i)] = std::uint8_t(i);
    const std::string round = image::decode_base64(to_base64(all));
    SEPPIA_TEST_EQ(round.size(), std::size_t{256});
    SEPPIA_TEST_CHECK(std::memcmp(round.data(), all.data(), 256) == 0);
}

void test_data_uri(const fs::path& fixtures) {
    const std::string png = to_base64(read_bytes(fixtures / "solid_red_40x40.png"));
    const image::Image ok = image::decode_data_uri("data:image/png;base64," + png);
    SEPPIA_TEST_EQ(ok.width_px, 40);
    SEPPIA_TEST_EQ(ok.height_px, 40);
    SEPPIA_TEST_EQ(ok.tokens(), 1);
    SEPPIA_TEST_EQ(image::decode_data_uri("DATA:image/jpeg;BASE64," + png).hash, ok.hash);
    SEPPIA_TEST_EQ(image::decode_data_uri("data:;base64," + png).hash, ok.hash);
    SEPPIA_TEST_THROWS((void)image::decode_data_uri("https://example.com/a.png"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_data_uri("x"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_data_uri("data:image/png;base64"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_data_uri("data:image/png," + png), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_data_uri("data:image/png;base64,"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_data_uri("data:image/png;base64,AAAAAAAA"), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode_data_uri("data:image/png;base64," + png.substr(0, 60)), image::Error);
}

void test_limits(const fs::path& fixtures) {
    SEPPIA_TEST_THROWS((void)image::decode(png_header(16000, 16000)), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode(png_header(100000, 100000)), image::Error);
    const std::vector<std::uint8_t> red = read_bytes(fixtures / "solid_red_40x40.png");
    image::Limits small;
    small.max_pixels = 1000;
    SEPPIA_TEST_THROWS((void)image::decode(red, small), image::Error);
    small = {};
    small.max_side_px = 39;
    SEPPIA_TEST_THROWS((void)image::decode(red, small), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode({}), image::Error);
}

void test_fit() {
    SEPPIA_TEST_EQ(image::tokens(40, 40), 1);
    SEPPIA_TEST_EQ(image::tokens(41, 40), 2);
    SEPPIA_TEST_EQ(image::tokens(1, 1), 1);
    SEPPIA_TEST_EQ(image::tokens(4096, 4096), image::k_max_tokens);
    SEPPIA_TEST_CHECK((image::fit(100, 60, 4096) == std::pair{100, 60}));

    const int sizes[][2] = {{3840, 2160}, {2160, 3840}, {4096, 4096}, {16384, 40},
                              {40, 16384},  {5000, 3},    {8000, 6000}};
    for (const auto& s : sizes) {
        for (const int max : {1, 16, 256, 1024, 4096}) {
            const auto [h, w] = image::fit(s[0], s[1], max);
            if (image::tokens(s[0], s[1]) <= max) {
                SEPPIA_TEST_EQ(h, s[0]);
                SEPPIA_TEST_EQ(w, s[1]);
                continue;
            }
            SEPPIA_TEST_CHECK(h >= 1 && w >= 1 && h <= s[0] && w <= s[1]);
            SEPPIA_TEST_CHECK(image::tokens(h, w) <= max);
            if (max >= 256 && std::min(s[0], s[1]) >= 2000) {
                SEPPIA_TEST_CHECK(image::tokens(h, w) * 10 >= max * 9);
                SEPPIA_TEST_CHECK(std::abs(double(h) / w - double(s[0]) / s[1]) < 0.01 * double(s[0]) / s[1]);
            }
        }
    }
}

void test_reduce(const fs::path& fixtures) {
    const std::vector<std::uint8_t> src = {0,  0,  0,  10, 20, 30, 100, 100, 100, 200, 200, 200,
                                             20, 20, 20, 30, 40, 50, 100, 100, 100, 0,   0,   0};
    const std::vector<std::uint8_t> out = image::reduce(src, 2, 4, 1, 2);
    SEPPIA_TEST_CHECK((out == std::vector<std::uint8_t>{15, 20, 25, 100, 100, 100}));

    const std::vector<std::uint8_t> flat(std::size_t(97) * 131 * 3, 177);
    const std::vector<std::uint8_t> small = image::reduce(flat, 97, 131, 31, 50);
    SEPPIA_TEST_EQ(small.size(), std::size_t(31) * 50 * 3);
    SEPPIA_TEST_CHECK(std::all_of(small.begin(), small.end(), [](std::uint8_t v) { return v == 177; }));

    const std::vector<std::uint8_t> row = {0, 0, 0, 90, 90, 90, 255, 255, 255};
    SEPPIA_TEST_CHECK((image::reduce(row, 1, 3, 1, 2) == std::vector<std::uint8_t>{30, 30, 30, 200, 200, 200}));

    const std::vector<std::uint8_t> medium = read_bytes(fixtures / "medium_720x680.png");
    image::Limits limits;
    limits.max_tokens = 64;
    const image::Image reduced = image::decode(medium, limits);
    SEPPIA_TEST_EQ(reduced.source_width_px, 720);
    SEPPIA_TEST_EQ(reduced.source_height_px, 680);
    SEPPIA_TEST_CHECK(reduced.tokens() <= 64 && reduced.tokens() >= 56 && reduced.width_px < 720);
    SEPPIA_TEST_EQ(reduced.rgb.size(), std::size_t(reduced.width_px) * reduced.height_px * 3);

    const image::Image whole = image::decode(medium);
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
        const image::Image img = image::decode(read_bytes(fixtures / f.name));
        SEPPIA_TEST_EQ(img.width_px, f.width_px);
        SEPPIA_TEST_EQ(img.height_px, f.height_px);
        SEPPIA_TEST_EQ(img.rgb.size(), std::size_t(f.width_px) * f.height_px * 3);
        SEPPIA_TEST_EQ(img.tokens(), image::tokens(f.height_px, f.width_px));
    }

    const image::Image red = image::decode(read_bytes(fixtures / "solid_red_40x40.png"));
    const image::Image blue = image::decode(read_bytes(fixtures / "solid_blue_40x40.png"));
    SEPPIA_TEST_CHECK(red.rgb[0] > 200 && red.rgb[1] < 50 && red.rgb[2] < 50);
    SEPPIA_TEST_CHECK(blue.rgb[0] < 50 && blue.rgb[1] < 50 && blue.rgb[2] > 200);
    SEPPIA_TEST_CHECK(red.hash != blue.hash && red.hash == image::hash_pixels(40, 40, red.rgb));

    const image::Image alpha_webp = image::decode(read_bytes(fixtures / "lossless_alpha_72x56.webp"));
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[0]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[1]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[2]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[8 * 3]), 153);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[8 * 3 + 1]), 153);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[8 * 3 + 2]), 153);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[16 * 3]), 204);
    SEPPIA_TEST_EQ(int(alpha_webp.rgb[24 * 3]), 153);

    const image::Image rgba_png = image::decode(read_bytes(fixtures / "rgba_64x64.png"));
    SEPPIA_TEST_EQ(rgba_png.width_px, 64);
    SEPPIA_TEST_EQ(rgba_png.height_px, 64);
    SEPPIA_TEST_EQ(int(rgba_png.rgb[0]), 204);
    const std::size_t png_row8 = std::size_t(8) * 64 * 3;
    const std::size_t png_row16 = std::size_t(16) * 64 * 3;
    SEPPIA_TEST_EQ(int(rgba_png.rgb[png_row8]), 153);
    SEPPIA_TEST_EQ(int(rgba_png.rgb[png_row16]), 204);

    const image::Image lossy = image::decode(read_bytes(fixtures / "lossy_160x120.webp"));
    SEPPIA_TEST_EQ(
        image::decode_data_uri("data:image/png;base64," + to_base64(read_bytes(fixtures / "lossy_160x120.webp"))).hash,
        lossy.hash);

    std::vector<std::uint8_t> webp_bytes = read_bytes(fixtures / "lossy_160x120.webp");
    std::vector<std::uint8_t> cut(webp_bytes.begin(), webp_bytes.begin() + std::ptrdiff_t(webp_bytes.size() / 2));
    SEPPIA_TEST_THROWS((void)image::decode(cut), image::Error);
    SEPPIA_TEST_THROWS((void)image::decode(std::vector<std::uint8_t>{'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'E', 'B', 'P'}),
                       image::Error);

    image::Limits small;
    small.max_side_px = 100;
    SEPPIA_TEST_THROWS((void)image::decode(webp_bytes, small), image::Error);
    small = {};
    small.max_tokens = 4;
    const image::Image reduced = image::decode(webp_bytes, small);
    SEPPIA_TEST_CHECK(reduced.tokens() <= 4 && reduced.source_width_px == 160);
}

void test_identity() {
    const std::vector<std::uint8_t> a(std::size_t(12) * 3, 7);
    std::vector<std::uint8_t> b = a;
    b[17] = 8;
    const std::uint64_t ha = image::hash_pixels(4, 3, a);
    SEPPIA_TEST_EQ(ha, image::hash_pixels(4, 3, a));
    SEPPIA_TEST_CHECK(ha != image::hash_pixels(4, 3, b));
    SEPPIA_TEST_CHECK(ha != image::hash_pixels(3, 4, a));
    SEPPIA_TEST_CHECK(ha != image::hash_pixels(6, 2, a));

    std::set<std::int32_t> ids;
    const std::uint64_t hb = image::hash_pixels(4, 3, b);
    for (int k = 0; k < 4096; ++k) {
        const std::int32_t id = image::token_id(ha, k);
        SEPPIA_TEST_CHECK(id < 0);
        SEPPIA_TEST_EQ(id, image::token_id(ha, k));
        ids.insert(id);
        SEPPIA_TEST_CHECK(id != image::token_id(hb, k));
    }
    SEPPIA_TEST_CHECK(ids.size() >= 4095);

    SEPPIA_TEST_EQ(image::hash_pixels(2, 1, std::vector<std::uint8_t>{1, 2, 3, 4, 5, 6}), 0x4b77e93260b6a733ull);
    SEPPIA_TEST_EQ(image::token_id(0x0123456789abcdefull, 0), -1193066522);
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
    });
}

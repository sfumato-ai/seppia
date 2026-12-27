#include "image/image.h"

#include "core/math.h"
#include "core/parse.h"

#include <stb/stb_image.h>
#include <webp/decode.h>
#include <webp/demux.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

namespace seppia::image {
namespace {

constexpr std::uint8_t k_hash_version = 1;
constexpr std::uint64_t k_hash_gamma = 0x9E3779B97F4A7C15ull;

int checked_tokens(const GridSpec& grid, int height_px, int width_px) {
    const int count = grid.tokens(height_px, width_px);
    if (count <= 0) throw Error("image has invalid token grid");
    return count;
}

void check_dimensions(int width_px, int height_px, int raw_channels, const Limits& limits,
                      bool is_16bit = false) {
    if (width_px < 1 || height_px < 1) throw Error("image has no pixels");
    const std::int64_t pixels = std::int64_t(width_px) * height_px;
    if (width_px > limits.max_side_px || height_px > limits.max_side_px ||
        pixels > limits.max_pixels) {
        throw Error("image of " + std::to_string(width_px) + "x" + std::to_string(height_px) +
                    " pixels is too large (at most " + std::to_string(limits.max_side_px) +
                    " per side and " + std::to_string(limits.max_pixels) + " in all)");
    }
    const std::size_t raw_bpp =
        static_cast<std::size_t>(std::clamp(raw_channels, 1, 4)) * (is_16bit ? 2u : 1u);
    const std::size_t bytes_per_pixel = raw_bpp + 3u;
    if (limits.max_decoded_bytes > 0 &&
        static_cast<std::uint64_t>(pixels) > limits.max_decoded_bytes / bytes_per_pixel) {
        throw Error("image of " + std::to_string(width_px) + "x" + std::to_string(height_px) +
                    " exceeds decoded memory limit of " +
                    std::to_string(limits.max_decoded_bytes) + " bytes");
    }
}

bool is_webp(std::span<const std::uint8_t> bytes) noexcept {
    return bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
           std::memcmp(bytes.data() + 8, "WEBP", 4) == 0;
}

bool is_png(std::span<const std::uint8_t> bytes) noexcept {
    static constexpr std::array<std::uint8_t, 8> k_sig = {
        0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
    };
    return bytes.size() >= k_sig.size() &&
           std::memcmp(bytes.data(), k_sig.data(), k_sig.size()) == 0;
}

std::uint32_t read_be32(const std::uint8_t* p) noexcept {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
           (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
}

std::uint32_t read_le32(const std::uint8_t* p) noexcept {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
           (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

int parse_tiff_exif_orientation(std::span<const std::uint8_t> tiff) noexcept {
    if (tiff.size() < 8) return 1;
    const std::uint8_t* t = tiff.data();
    const std::size_t tlen = tiff.size();
    const bool le = (t[0] == 'I' && t[1] == 'I');
    if (!le && !(t[0] == 'M' && t[1] == 'M')) return 1;
    auto r16 = [&](std::size_t o) noexcept {
        return std::uint16_t(le ? (t[o] | (std::uint16_t(t[o + 1]) << 8))
                                : ((std::uint16_t(t[o]) << 8) | t[o + 1]));
    };
    auto r32 = [&](std::size_t o) noexcept {
        return le ? (std::uint32_t(r16(o)) | (std::uint32_t(r16(o + 2)) << 16))
                  : ((std::uint32_t(r16(o)) << 16) | r16(o + 2));
    };
    const std::size_t ifd = r16(2) == 0x002Au ? r32(4) : 0u;
    if (ifd < 8 || ifd + 2 > tlen) return 1;
    for (std::size_t i = 0, n = r16(ifd); i < n && ifd + 2 + (i + 1) * 12 <= tlen; ++i) {
        const std::size_t e = ifd + 2 + i * 12;
        if (r16(e) == 0x0112u && r16(e + 2) == 3u && r32(e + 4) == 1u) {
            return (r16(e + 8) >= 1 && r16(e + 8) <= 8) ? static_cast<int>(r16(e + 8)) : 1;
        }
    }
    return 1;
}

int parse_jpeg_exif_orientation(std::span<const std::uint8_t> bytes) noexcept {
    if (bytes.size() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8) return 1;
    for (std::size_t pos = 2; pos + 1 < bytes.size();) {
        if (bytes[pos] != 0xFF) return 1;
        while (pos < bytes.size() && bytes[pos] == 0xFF) ++pos;
        if (pos >= bytes.size()) return 1;
        const std::uint8_t m = bytes[pos++];
        if (m == 0xD9 || m == 0xDA) return 1;
        if ((m >= 0xD0 && m <= 0xD8) || m == 0x01) continue;
        if (pos + 2 > bytes.size()) return 1;
        const std::size_t len = (std::size_t(bytes[pos]) << 8) | bytes[pos + 1];
        if (len < 2 || pos + len > bytes.size()) return 1;
        if (m == 0xE1 && len >= 16 && std::memcmp(bytes.data() + pos + 2, "Exif\0\0", 6) == 0) {
            return parse_tiff_exif_orientation(bytes.subspan(pos + 8, len - 8));
        }
        pos += len;
    }
    return 1;
}

bool prescan_png_is_16bit(std::span<const std::uint8_t> bytes, const Limits& limits) {
    bool is_16bit = false;
    if (!is_png(bytes)) return false;
    std::size_t pos = 8;
    std::size_t total_idat_bytes = 0;
    const std::size_t max_idat_bytes =
        limits.max_decoded_bytes > 0 ? std::max<std::size_t>(limits.max_decoded_bytes, std::size_t{16} << 20)
                                     : (std::size_t{192} << 20);
    while (pos + 12 <= bytes.size()) {
        const std::uint32_t len = read_be32(bytes.data() + pos);
        if (len > 0x7FFFFFFFu || std::size_t(len) > bytes.size() - pos - 12u) {
            throw Error("PNG image has malformed or truncated chunk");
        }
        const std::uint8_t* type = bytes.data() + pos + 4;
        const std::span<const std::uint8_t> payload = bytes.subspan(pos + 8, len);
        if (std::memcmp(type, "IHDR", 4) == 0 && len >= 13) {
            is_16bit = (payload[8] == 16u);
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            if (len > max_idat_bytes || total_idat_bytes > max_idat_bytes - len) {
                throw Error("PNG image compressed data exceeds decoded memory limit");
            }
            total_idat_bytes += len;
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos += 12u + std::size_t(len);
    }
    return is_16bit;
}

int parse_webp_exif_orientation(std::span<const std::uint8_t> bytes) noexcept {
    if (!is_webp(bytes)) return 1;
    std::size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const std::uint8_t* fourcc = bytes.data() + pos;
        const std::uint32_t len = read_le32(bytes.data() + pos + 4);
        if (std::size_t(len) > bytes.size() - pos - 8u) return 1;
        if (std::memcmp(fourcc, "EXIF", 4) == 0) {
            std::span<const std::uint8_t> payload = bytes.subspan(pos + 8, len);
            if (payload.size() >= 6 && std::memcmp(payload.data(), "Exif\0\0", 6) == 0) {
                payload = payload.subspan(6);
            }
            return parse_tiff_exif_orientation(payload);
        }
        const std::size_t advance = 8u + std::size_t(len) + (std::size_t(len) & 1u);
        if (advance > bytes.size() - pos) return 1;
        pos += advance;
    }
    return 1;
}

int parse_png_exif_orientation(std::span<const std::uint8_t> bytes) noexcept {
    if (!is_png(bytes)) return 1;
    std::size_t pos = 8;
    while (pos + 12 <= bytes.size()) {
        const std::uint32_t len = read_be32(bytes.data() + pos);
        if (len > 0x7FFFFFFFu || std::size_t(len) > bytes.size() - pos - 12u) return 1;
        const std::uint8_t* type = bytes.data() + pos + 4;
        if (std::memcmp(type, "eXIf", 4) == 0) {
            return parse_tiff_exif_orientation(bytes.subspan(pos + 8, len));
        }
        if (std::memcmp(type, "IEND", 4) == 0) break;
        pos += 12u + std::size_t(len);
    }
    return 1;
}

void apply_exif_orientation(std::vector<std::uint8_t>& rgb, int& width_px, int& height_px, int orient) {
    if (orient <= 1 || orient > 8) return;
    static constexpr std::array<std::pair<int, int>, 9> k_map = {{
        {0, 2}, {0, 2}, {1, 2}, {1, 3}, {0, 3}, {2, 0}, {3, 0}, {3, 1}, {2, 1},
    }};
    const int w = width_px, h = height_px, dw = orient >= 5 ? h : w, dh = orient >= 5 ? w : h;
    const auto [ix, iy] = k_map[static_cast<std::size_t>(orient)];
    std::vector<std::uint8_t> out(rgb.size());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int c[4] = {x, w - 1 - x, y, h - 1 - y};
            std::memcpy(out.data() + (std::size_t(c[iy]) * dw + c[ix]) * 3,
                        rgb.data() + (std::size_t(y) * w + x) * 3, 3);
        }
    }
    rgb = std::move(out);
    width_px = dw;
    height_px = dh;
}

void composite_to_rgb(const std::uint8_t* src, int width_px, int height_px, int channels,
                      std::vector<std::uint8_t>& rgb, AlphaBg alpha_bg) {
    std::uint8_t* dst = rgb.data();
    const bool white_bg = (alpha_bg == AlphaBg::white);

    if (channels == 3) {
        std::memcpy(dst, src, rgb.size());
        return;
    }
    if (channels == 1) {
        const std::size_t pixel_count = std::size_t(width_px) * height_px;
        for (std::size_t i = 0; i < pixel_count; ++i, dst += 3) {
            const std::uint8_t g = src[i];
            dst[0] = g;
            dst[1] = g;
            dst[2] = g;
        }
        return;
    }
    if (channels == 2) {
        for (int y = 0; y < height_px; ++y) {
            const int y_tile = y >> 3;
            for (int x = 0; x < width_px; ++x, src += 2, dst += 3) {
                const int a = src[1];
                const int bg = white_bg ? 255 : (((y_tile + (x >> 3)) & 1) == 0 ? 204 : 153);
                const auto v = std::uint8_t((int(src[0]) * a + bg * (255 - a) + 127) / 255);
                dst[0] = v;
                dst[1] = v;
                dst[2] = v;
            }
        }
        return;
    }
    for (int y = 0; y < height_px; ++y) {
        const int y_tile = y >> 3;
        for (int x = 0; x < width_px; ++x, src += 4, dst += 3) {
            const int a = src[3];
            const int bg = white_bg ? 255 : (((y_tile + (x >> 3)) & 1) == 0 ? 204 : 153);
            const int bg_term = bg * (255 - a) + 127;
            dst[0] = std::uint8_t((int(src[0]) * a + bg_term) / 255);
            dst[1] = std::uint8_t((int(src[1]) * a + bg_term) / 255);
            dst[2] = std::uint8_t((int(src[2]) * a + bg_term) / 255);
        }
    }
}

void decode_webp_to_rgb(std::span<const std::uint8_t> bytes, const Limits& limits, int& width_out,
                        int& height_out, std::vector<std::uint8_t>& rgb) {
    WebPBitstreamFeatures features;
    if (WebPGetFeatures(bytes.data(), bytes.size(), &features) != VP8_STATUS_OK) {
        throw Error("image is not a valid WebP file");
    }
    const int raw_channels = (features.has_animation || features.has_alpha) ? 4 : 3;
    check_dimensions(features.width, features.height, raw_channels, limits);
    width_out = features.width;
    height_out = features.height;
    rgb.resize(std::size_t(width_out) * height_out * 3);

    if (features.has_animation) {
        WebPAnimDecoderOptions options;
        if (!WebPAnimDecoderOptionsInit(&options)) throw Error("WebP image could not be decoded");
        options.color_mode = MODE_RGBA;
        options.use_threads = 0;
        const WebPData data{bytes.data(), bytes.size()};
        const std::unique_ptr<WebPAnimDecoder, void (*)(WebPAnimDecoder*)> decoder(
            WebPAnimDecoderNew(&data, &options), &WebPAnimDecoderDelete);
        std::uint8_t* canvas = nullptr;
        int timestamp = 0;
        if (!decoder || !WebPAnimDecoderGetNext(decoder.get(), &canvas, &timestamp)) {
            throw Error("WebP image could not be decoded");
        }
        if (features.has_alpha) {
            composite_to_rgb(canvas, width_out, height_out, 4, rgb, limits.grid.alpha_bg);
        } else {
            const std::size_t pixel_count = std::size_t(width_out) * height_out;
            std::uint8_t* dst = rgb.data();
            for (std::size_t i = 0; i < pixel_count; ++i, dst += 3) {
                dst[0] = canvas[i * 4 + 0];
                dst[1] = canvas[i * 4 + 1];
                dst[2] = canvas[i * 4 + 2];
            }
        }
        return;
    }

    int decoded_w = 0;
    int decoded_h = 0;
    std::uint8_t* pixels =
        features.has_alpha ? WebPDecodeRGBA(bytes.data(), bytes.size(), &decoded_w, &decoded_h)
                           : WebPDecodeRGB(bytes.data(), bytes.size(), &decoded_w, &decoded_h);
    if (!pixels) throw Error("WebP image could not be decoded");
    const std::unique_ptr<std::uint8_t, void (*)(void*)> guard(pixels, &WebPFree);
    if (decoded_w != width_out || decoded_h != height_out) {
        throw Error("WebP image could not be decoded");
    }
    composite_to_rgb(pixels, width_out, height_out, features.has_alpha ? 4 : 3, rgb,
                     limits.grid.alpha_bg);
}

void decode_stb_to_rgb(std::span<const std::uint8_t> bytes, const Limits& limits, bool is_16bit,
                       int& width_out, int& height_out, std::vector<std::uint8_t>& rgb) {
    std::vector<std::uint8_t> bmp_copy;
    bool flip_top_down_bmp = false;
    if (bytes.size() >= 26 && bytes[0] == 'B' && bytes[1] == 'M') {
        auto rd32 = [&](std::size_t o) noexcept {
            return std::uint32_t(bytes[o]) | (std::uint32_t(bytes[o + 1]) << 8) |
                   (std::uint32_t(bytes[o + 2]) << 16) | (std::uint32_t(bytes[o + 3]) << 24);
        };
        const auto bi_h = static_cast<std::int32_t>(rd32(22));
        if (rd32(14) >= 40 && bi_h < 0) {
            if (bi_h == std::numeric_limits<std::int32_t>::min()) {
                throw Error("image has invalid BMP height");
            }
            const auto pos_h = static_cast<std::uint32_t>(-static_cast<std::int64_t>(bi_h));
            bmp_copy.assign(bytes.begin(), bytes.end());
            for (std::size_t i = 0; i < 4; ++i) {
                bmp_copy[22 + i] = static_cast<std::uint8_t>(pos_h >> (i * 8));
            }
            bytes = bmp_copy;
            flip_top_down_bmp = true;
        }
    }
    const int length = int(bytes.size());
    int width_px = 0;
    int height_px = 0;
    int channels = 0;
    const std::size_t base_budget =
        limits.max_decoded_bytes > 0 ? limits.max_decoded_bytes : (std::size_t{192} << 20);
    const std::size_t stbi_budget =
        base_budget > std::numeric_limits<std::size_t>::max() - (std::size_t{512} << 10)
            ? base_budget
            : (base_budget + (std::size_t{512} << 10));
    DecodeScope decode_scope(stbi_budget);
    if (!stbi_info_from_memory(bytes.data(), length, &width_px, &height_px, &channels)) {
        if (decode_scope.exceeded()) {
            throw Error("image exceeds decoded memory limit of " + std::to_string(base_budget) +
                        " bytes");
        }
        throw Error("image is not a supported PNG, JPEG, WebP, GIF or BMP file");
    }
    check_dimensions(width_px, height_px, channels, limits, is_16bit);
    stbi_uc* pixels =
        stbi_load_from_memory(bytes.data(), length, &width_px, &height_px, &channels, 0);
    if (!pixels) {
        if (decode_scope.exceeded()) {
            throw Error("image exceeds decoded memory limit of " + std::to_string(base_budget) +
                        " bytes");
        }
        const char* reason = stbi_failure_reason();
        throw Error(std::string("image could not be decoded") +
                    (reason ? std::string(": ") + reason : std::string()));
    }
    const std::unique_ptr<std::uint8_t, void (*)(void*)> guard(
        pixels, +[](void* p) { stbi_image_free(p); });
    if (channels < 1 || channels > 4) throw Error("image has an unsupported number of channels");
    check_dimensions(width_px, height_px, channels, limits, is_16bit);
    if (flip_top_down_bmp && height_px > 1) {
        const std::size_t row_bytes = std::size_t(width_px) * std::size_t(channels);
        for (int y = 0; y < height_px / 2; ++y) {
            std::swap_ranges(pixels + std::size_t(y) * row_bytes,
                             pixels + std::size_t(y + 1) * row_bytes,
                             pixels + std::size_t(height_px - 1 - y) * row_bytes);
        }
    }
    width_out = width_px;
    height_out = height_px;
    rgb.resize(std::size_t(width_out) * height_out * 3);
    composite_to_rgb(pixels, width_out, height_out, channels, rgb, limits.grid.alpha_bg);
}

}  // namespace

std::pair<int, int> fit(int height_px, int width_px, int max_tokens, int tile_px) {
    GridSpec g{};
    g.tile_px = tile_px > 0 ? tile_px : k_tile_px;
    g.max_tokens = max_tokens;
    return fit(height_px, width_px, g);
}

std::pair<int, int> fit(int height_px, int width_px, const GridSpec& grid) {
    const int step = grid.tile_px > 0 ? grid.tile_px : k_tile_px;
    const int max_tokens = std::max(1, grid.max_tokens);
    GridSpec eff = grid;
    eff.tile_px = step;
    if (checked_tokens(eff, height_px, width_px) <= max_tokens) return {height_px, width_px};
    const int usable = std::max(1, max_tokens - eff.image_extra_tokens);
    const double scale =
        std::sqrt(double(usable) * step * step / (double(height_px) * double(width_px)));
    const bool wide = width_px >= height_px;
    const int orig_longer = wide ? width_px : height_px;
    const int max_longer =
        eff.max_side_px > 0 ? std::min(orig_longer, eff.max_side_px) : orig_longer;
    int longer = static_cast<int>(std::clamp(orig_longer * scale, 1.0, double(max_longer)));
    const double ratio = double(wide ? height_px : width_px) / double(orig_longer);
    for (;; --longer) {
        const int shorter = std::max(1, int(std::lround(longer * ratio)));
        const int h = wide ? shorter : longer;
        const int w = wide ? longer : shorter;
        if (checked_tokens(eff, h, w) <= max_tokens || longer == 1) return {h, w};
    }
}

std::string decode_base64(std::string_view text) {
    static constexpr auto k_table = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        constexpr std::string_view k_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(k_alphabet[std::size_t(i)])] = std::int8_t(i);
        return t;
    }();
    std::string out;
    out.reserve(text.size() / 4 * 3 + 3);
    std::uint32_t buffer = 0;
    int bits = 0;
    std::size_t symbols = 0;
    std::size_t pad_count = 0;
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') {
            ++pad_count;
            if (pad_count > 2u) throw Error("image data is not valid base64");
            continue;
        }
        const int v = k_table[c];
        if (v < 0 || pad_count > 0u) throw Error("image data is not valid base64");
        buffer = (buffer << 6) | std::uint32_t(v);
        bits += 6;
        ++symbols;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(char((buffer >> bits) & 0xFF));
        }
    }
    if (symbols % 4 == 1) throw Error("image data is not valid base64");
    if (pad_count > 0u && ((symbols + pad_count) % 4u != 0u || symbols == 0u)) {
        throw Error("image data is not valid base64");
    }
    return out;
}

std::uint64_t hash_pixels(int width_px, int height_px, std::span<const std::uint8_t> rgb) noexcept {
    std::uint64_t h =
        math::fmix64((std::uint64_t(std::uint32_t(width_px)) << 32) | std::uint32_t(height_px)) ^ k_hash_version;
    const std::uint8_t* p = rgb.data();
    std::size_t n = rgb.size();
    for (; n >= 8; p += 8, n -= 8) {
        std::uint64_t word = 0;
        std::memcpy(&word, p, 8);
        h = math::fmix64(h + k_hash_gamma + word);
    }
    if (n > 0) {
        std::uint64_t word = 0;
        std::memcpy(&word, p, n);
        h = math::fmix64(h + k_hash_gamma + word);
    }
    return math::fmix64(h ^ std::uint64_t(rgb.size()));
}

std::int32_t token_id(std::uint64_t hash, int index) noexcept {
    const std::uint64_t v = math::fmix64(hash ^ (std::uint64_t(std::uint32_t(index)) + 1) * k_hash_gamma) >> 33;
    return std::int32_t(-1 - std::int64_t(v));
}

int exif_orientation(std::span<const std::uint8_t> bytes) noexcept {
    if (is_png(bytes)) return parse_png_exif_orientation(bytes);
    if (is_webp(bytes)) return parse_webp_exif_orientation(bytes);
    return parse_jpeg_exif_orientation(bytes);
}

Image decode(std::span<const std::uint8_t> bytes, const Limits& limits) {
    if (bytes.empty()) throw Error("image is empty");
    if (bytes.size() > std::size_t(0x7FFFFFFF)) throw Error("image is too large");
    int width_px = 0;
    int height_px = 0;
    std::vector<std::uint8_t> rgb;
    if (is_webp(bytes)) {
        decode_webp_to_rgb(bytes, limits, width_px, height_px, rgb);
    } else {
        const bool is_16bit = prescan_png_is_16bit(bytes, limits);
        decode_stb_to_rgb(bytes, limits, is_16bit, width_px, height_px, rgb);
    }

    Image image;
    apply_exif_orientation(rgb, width_px, height_px, exif_orientation(bytes));
    image.source_width_px = width_px;
    image.source_height_px = height_px;

    GridSpec eff = limits.grid;
    eff.tile_px = limits.tile_px > 0 ? limits.tile_px : (eff.tile_px > 0 ? eff.tile_px : k_tile_px);
    const int cap = std::clamp(limits.max_tokens, 1, k_max_tokens);
    eff.max_tokens = eff.max_tokens > 0 ? std::min(eff.max_tokens, cap) : cap;
    int out_height_px = height_px;
    int out_width_px = width_px;
    if (checked_tokens(eff, height_px, width_px) > eff.max_tokens) {
        std::tie(out_height_px, out_width_px) = fit(height_px, width_px, eff);
        if (checked_tokens(eff, out_height_px, out_width_px) > eff.max_tokens) {
            throw Error("image exceeds maximum token limit");
        }
        if (out_height_px != height_px || out_width_px != width_px) {
            rgb = reduce(rgb, height_px, width_px, out_height_px, out_width_px);
        }
    }
    image.width_px = out_width_px;
    image.height_px = out_height_px;
    image.tile_px = eff.tile_px;
    image.grid = eff;
    image.rgb = std::move(rgb);
    image.hash = hash_pixels(image.width_px, image.height_px, image.rgb);
    return image;
}

Image decode_data_uri(std::string_view uri, const Limits& limits) {
    if (!parse::starts_with_icase(uri, "data:")) throw Error("only data: URIs are supported for images");
    const std::size_t comma = uri.find(',');
    if (comma == std::string_view::npos) throw Error("image data: URI has no data");
    const std::string_view header = uri.substr(5, comma - 5);
    constexpr std::string_view k_marker = ";base64";
    if (header.size() < k_marker.size() || !parse::starts_with_icase(header.substr(header.size() - k_marker.size()), k_marker)) {
        throw Error("image data: URI must be base64-encoded (data:image/png;base64,...)");
    }
    const std::string bytes = decode_base64(uri.substr(comma + 1));
    return decode(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
                  limits);
}

}  // namespace seppia::image

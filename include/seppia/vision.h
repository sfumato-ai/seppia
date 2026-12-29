#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::vision {

enum class ResizePolicy : uint8_t {
    area_u8 = 0,
    max_side_deferred_f32 = 1,
    smart_resize_deferred = 2,
};

enum class AlphaBg : uint8_t {
    checkerboard = 0,
    white = 1,
};

struct GridDims {
    int rows = 0;
    int cols = 0;
    int tokens = 0;
    constexpr bool operator==(const GridDims&) const noexcept = default;
};

struct GridSpec {
    int tile_px = 40;
    int row_extra_tokens = 0;
    int image_extra_tokens = 0;
    int min_pixels = 0;
    int max_tokens = 4096;
    int max_side_px = 0;
    ResizePolicy resize_policy = ResizePolicy::area_u8;
    AlphaBg alpha_bg = AlphaBg::checkerboard;

    constexpr GridDims dims(int height_px, int width_px) const noexcept {
        if (height_px <= 0 || width_px <= 0 || row_extra_tokens < 0 || image_extra_tokens < 0) {
            return {};
        }
        const int step = tile_px > 0 ? tile_px : 40;
        int rows = 0;
        int cols = 0;
        if (resize_policy == ResizePolicy::smart_resize_deferred) {
            rows = round_axis(height_px, step);
            cols = round_axis(width_px, step);
            const int64_t tiles = int64_t{rows} * cols;
            const int64_t cap = max_tokens > 0 ? max_tokens : 4096;
            const int64_t tile_area = int64_t{step} * step;
            if (tiles > cap) {
                rows = (std::max)(1, floor_root(cap * height_px / width_px));
                cols = (std::max)(1, floor_root(cap * width_px / height_px));
            } else if (min_pixels > 0 && tiles <= (min_pixels - 1) / tile_area) {
                rows = 1 + floor_root((int64_t{min_pixels} * height_px - 1) / width_px / tile_area);
                cols = 1 + floor_root((int64_t{min_pixels} * width_px - 1) / height_px / tile_area);
            }
            if (int64_t{rows} * cols > cap) {
                if (cols >= rows) {
                    rows = (std::min)(rows, static_cast<int>(cap));
                    cols = (std::max)(1, static_cast<int>(cap / rows));
                } else {
                    cols = (std::min)(cols, static_cast<int>(cap));
                    rows = (std::max)(1, static_cast<int>(cap / cols));
                }
            }
        } else {
            const int longest = (std::max)(height_px, width_px);
            if (max_side_px > 0 && longest > max_side_px) {
                height_px = round_axis(int64_t{height_px} * max_side_px, longest);
                width_px = round_axis(int64_t{width_px} * max_side_px, longest);
            }
            rows = 1 + (height_px - 1) / step;
            cols = 1 + (width_px - 1) / step;
        }
        const int64_t count = rows * (int64_t{cols} + row_extra_tokens) + image_extra_tokens;
        if (!std::in_range<int>(count)) return {};
        return {rows, cols, static_cast<int>(count)};
    }

    constexpr int tokens(int height_px, int width_px) const noexcept {
        return dims(height_px, width_px).tokens;
    }

    constexpr bool operator==(const GridSpec&) const noexcept = default;

  private:
    static constexpr int round_axis(int64_t numerator, int denominator) noexcept {
        const auto whole = numerator / denominator;
        const auto twice_remainder = 2 * (numerator % denominator);
        const bool round_up =
            twice_remainder > denominator || (twice_remainder == denominator && whole % 2 != 0);
        return (std::max)(1, static_cast<int>(whole + round_up));
    }

    static constexpr int floor_root(int64_t value) noexcept {
        const auto bits = std::bit_width(static_cast<uint64_t>(value));
        int64_t root = int64_t{1} << ((bits + 1) / 2);
        while (root * root > value) root = (root + value / root) / 2;
        return static_cast<int>(root);
    }
};

static_assert(std::is_trivially_copyable_v<GridDims>);
static_assert(std::is_trivially_copyable_v<GridSpec>);

}  // namespace seppia::vision

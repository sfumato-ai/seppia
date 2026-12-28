#pragma once

#include "core/bump.h"
#include "weights/io/checkpoint.h"
#include "image/image.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models::vision_host {

inline constexpr std::size_t k_align_bytes = 256;
inline constexpr std::size_t k_blas_ws_bytes = std::size_t{8} << 20;
inline constexpr std::size_t k_weight_group_8bit = 128;
inline constexpr std::size_t k_weight_group_mxfp8 = 32;
inline constexpr std::size_t k_weight_group_int4 = 32;
inline constexpr std::size_t k_weight_group_nvfp4 = 16;

constexpr std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("vision: size overflow");
    }
    return a * b;
}

constexpr std::size_t sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error("vision: size overflow");
    }
    return a + b;
}

constexpr int dimension(std::size_t value) {
    if (value == 0 || value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("vision: invalid dimension");
    }
    return static_cast<int>(value);
}

constexpr int area(int height, int width, int channels = 1) {
    if (height <= 0 || width <= 0 || channels <= 0) {
        throw std::invalid_argument("vision: invalid dimensions");
    }
    return dimension(product(product(height, width), channels));
}

struct TileGrid {
    int rows = 0;
    int cols = 0;
    int tiles = 0;
    int sequence_padded = 0;
    int tiles_padded = 0;
};

constexpr TileGrid tile_grid(int height, int width, int tile, bool has_cls) {
    (void)area(height, width, 3);
    (void)dimension(tile);
    TileGrid grid{};
    grid.rows = 1 + (height - 1) / tile;
    grid.cols = 1 + (width - 1) / tile;
    grid.tiles = area(grid.rows, grid.cols);
    const auto sequence = sum(product(grid.tiles, 4), has_cls ? 1 : 0);
    grid.sequence_padded = dimension((sequence + 63) / 64 * 64);
    grid.tiles_padded = dimension((static_cast<std::size_t>(grid.tiles) + 15) / 16 * 16);
    return grid;
}

struct EncodeGrid {
    int merged_h = 0;
    int merged_w = 0;
    int grid_h = 0;
    int grid_w = 0;
    int target_h = 0;
    int target_w = 0;
    int n_patches = 0;
    int merged_tokens = 0;
    int total_tokens = 0;
};

constexpr EncodeGrid encode_grid(const image::GridSpec& spec, int height, int width, int merge,
                                 int patch) {
    (void)area(height, width, 3);
    const auto gd = spec.dims(height, width);
    EncodeGrid p{};
    p.merged_h = gd.rows;
    p.merged_w = gd.cols;
    p.grid_h = area(gd.rows, merge);
    p.grid_w = area(gd.cols, merge);
    p.target_h = area(p.grid_h, patch);
    p.target_w = area(p.grid_w, patch);
    (void)area(p.target_h, p.target_w, 3);
    p.n_patches = area(p.grid_h, p.grid_w);
    p.merged_tokens = area(gd.rows, gd.cols);
    p.total_tokens = gd.tokens;
    return p;
}

struct ImageMemory {
    std::size_t output_bytes = 0;
    std::size_t temporary_bytes = 0;
    std::size_t scratch_growth_bytes = 0;
    std::size_t stage_growth_bytes = 0;
};

constexpr std::size_t growth(std::size_t needed, std::size_t capacity) {
    return needed > capacity ? needed - capacity : 0;
}

template <class Buffer>
Buffer take_workspace(Buffer& cached, std::size_t growth_bytes) {
    if (growth_bytes == 0) return std::move(cached);
    const auto needed = sum(cached.bytes(), growth_bytes);
    cached.reset();
    return Buffer(needed);
}

constexpr std::size_t embedding_bytes(int rows, int hidden) {
    return product(area(rows, hidden), sizeof(uint16_t));
}

struct StagePlan {
    std::size_t slot_stride_bytes = 0;
    std::size_t total_bytes = 0;
};

constexpr StagePlan plan_stage(std::size_t prologue_bytes, std::size_t layer_stride_bytes,
                               std::size_t epilogue_bytes) {
    const std::size_t slot = std::max(prologue_bytes, layer_stride_bytes);
    return {slot, std::max(product(2, slot), epilogue_bytes)};
}

struct Layout {
    std::size_t resident_bytes = 0;
    std::size_t stage_bytes = 0;
    std::optional<weights::QuantFormat> format;

    constexpr bool operator==(const Layout&) const noexcept = default;
};

struct TowerDims {
    std::size_t hidden = 0;
    std::size_t intermediate = 0;
    std::size_t patch_in = 0;
    std::size_t merge_in = 0;
    std::size_t llm_hidden = 0;
};

constexpr TowerDims tower_dims(int hidden, int intermediate, int patch, int merge, int llm_hidden) {
    TowerDims dims{};
    dims.hidden = dimension(hidden);
    dims.intermediate = dimension(intermediate);
    dims.patch_in = area(patch, patch, 3);
    dims.merge_in = area(merge, merge, hidden);
    dims.llm_hidden = dimension(llm_hidden);
    return dims;
}

struct TowerLayout {
    weights::QuantFormat format = weights::QuantFormat::bf16;
    std::size_t prologue_off = 0;
    std::size_t prologue_bytes = 0;
    std::size_t layers_off = 0;
    std::size_t layer_stride_bytes = 0;
    std::size_t epilogue_off = 0;
    std::size_t epilogue_bytes = 0;
    std::size_t total_bytes = 0;

    constexpr void finalize(std::size_t layers) {
        layers_off = prologue_bytes;
        epilogue_off = sum(layers_off, product(layers, layer_stride_bytes));
        total_bytes = sum(epilogue_off, epilogue_bytes);
    }

    constexpr StagePlan stage() const {
        return plan_stage(prologue_bytes, layer_stride_bytes, epilogue_bytes);
    }

    constexpr Layout footprint() const { return {total_bytes, stage().total_bytes, format}; }
};

inline void verify_layout(Layout actual, const std::optional<Layout>& grant) {
    if (grant && actual != *grant) {
        throw std::runtime_error("vision: layout changed since admission");
    }
}

inline std::size_t alloc_off(Bump& b, std::size_t bytes) {
    const std::size_t off = b.used_bytes(k_align_bytes);
    (void)b.alloc<std::byte>(bytes, k_align_bytes);
    return off;
}

inline std::size_t matrix_bytes(std::size_t rows, std::size_t cols, weights::QuantFormat fmt) {
    if (fmt == weights::QuantFormat::bf16) return product(product(rows, cols), 2);
    if (fmt == weights::QuantFormat::int4 || fmt == weights::QuantFormat::nvfp4) {
        if (cols % 2) throw std::invalid_argument("vision: odd 4-bit matrix width");
        return product(rows, cols / 2);
    }
    return product(rows, cols);
}

inline const weights::checkpoint::TensorInfo* find_first(
    const weights::checkpoint::Bundle& b, std::initializer_list<std::string_view> names) noexcept {
    for (std::string_view n : names) {
        if (const auto* t = b.find(n)) return t;
    }
    return nullptr;
}

inline bool has_projection(const weights::checkpoint::Bundle& bundle,
                           std::initializer_list<std::string_view> names, int rows, int cols) {
    const auto* tensor = find_first(bundle, names);
    if (!tensor || tensor->shape.size() != 2u) return false;
    const bool reversed = tensor->source_container == weights::Container::gguf;
    return tensor->shape[reversed ? 1 : 0] == rows && tensor->shape[reversed ? 0 : 1] == cols;
}

}  // namespace seppia::models::vision_host

namespace seppia::models {

inline std::vector<PromptImage> filter_active_prompt_images(std::span<const PromptImage> images,
                                                            const image::GridSpec& grid,
                                                            int start_pos, int end_pos) {
    std::vector<PromptImage> out;
    for (const PromptImage& img : images) {
        (void)vision_host::area(img.height_px, img.width_px, 3);
        const int64_t n_tokens = grid.tokens(img.height_px, img.width_px);
        if (img.token_pos + n_tokens > start_pos && img.token_pos < end_pos) {
            out.push_back(img);
        }
    }
    return out;
}

template <class Encoder>
std::size_t measure_vision_request(std::span<const PromptImage> images, Encoder* encoder) {
    if (encoder == nullptr) return 0;
    std::size_t outputs = 0;
    std::size_t scratch = 0;
    std::size_t stage = 0;
    std::size_t peak = 0;
    for (const PromptImage& img : images) {
        const auto m = encoder->measure_image(img.height_px, img.width_px);
        outputs = vision_host::sum(outputs, m.output_bytes);
        scratch = std::max(scratch, m.scratch_growth_bytes);
        stage = std::max(stage, m.stage_growth_bytes);
        const auto retained = vision_host::sum(outputs, vision_host::sum(scratch, stage));
        peak = std::max(peak, vision_host::sum(retained, m.temporary_bytes));
    }
    return peak;
}

}  // namespace seppia::models

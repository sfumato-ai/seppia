#pragma once

#include "core/bump.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"
#include "vision/config.h"
#include "vision/image.h"
#include "weights/io/checkpoint.h"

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

namespace seppia::vision {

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

struct VisionPrologueOffsets {
    std::size_t patch_w = 0;
    std::size_t patch_b = 0;
    std::size_t pos = 0;
    std::size_t inv_freq = 0;
};

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;
    std::size_t ln1_b = 0;
    std::size_t ln2_w = 0;
    std::size_t ln2_b = 0;
    std::size_t bqkv = 0;
    std::size_t bo = 0;
    std::size_t bfc = 0;
    std::size_t bproj = 0;
    std::size_t wqkv = 0;
    std::size_t wqkv_scale = 0;
    std::size_t wqkv_row_scale = 0;
    std::size_t wqkv_inv_row_scale = 0;
    std::size_t wo = 0;
    std::size_t wo_scale = 0;
    std::size_t wo_row_scale = 0;
    std::size_t wo_inv_row_scale = 0;
    std::size_t fc = 0;
    std::size_t fc_scale = 0;
    std::size_t fc_row_scale = 0;
    std::size_t fc_inv_row_scale = 0;
    std::size_t proj = 0;
    std::size_t proj_scale = 0;
    std::size_t proj_row_scale = 0;
    std::size_t proj_inv_row_scale = 0;
};

struct VisionEpilogueOffsets {
    std::size_t post_ln_w = 0;
    std::size_t post_ln_b = 0;
    std::size_t proj_in = 0;
    std::size_t proj_in_scale = 0;
    std::size_t proj_in_row_scale = 0;
    std::size_t proj_in_inv_row_scale = 0;
    std::size_t proj_in_bias = 0;
    std::size_t proj_out = 0;
    std::size_t proj_out_scale = 0;
    std::size_t proj_out_row_scale = 0;
    std::size_t proj_out_inv_row_scale = 0;
    std::size_t proj_out_bias = 0;
};

struct VitMergerLayout {
    TowerLayout tower{};
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};

    constexpr StagePlan stage() const { return tower.stage(); }
    constexpr Layout footprint() const { return tower.footprint(); }
};

constexpr bool fmt_has_group_scales(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::int8 || fmt == weights::QuantFormat::int4 ||
           fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::nvfp4;
}

constexpr bool fmt_has_row_scales(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::mxfp8 ||
           fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::int4;
}

constexpr bool fmt_has_inv_row_scales(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::nvfp4 ||
           fmt == weights::QuantFormat::int4;
}

constexpr std::size_t group_scale_bytes(std::size_t rows, std::size_t cols,
                                        weights::QuantFormat fmt) noexcept {
    if (fmt == weights::QuantFormat::int8) return rows * (cols / k_weight_group_8bit) * sizeof(float);
    if (fmt == weights::QuantFormat::int4) return rows * (cols / k_weight_group_int4) * sizeof(float);
    if (fmt == weights::QuantFormat::mxfp8) return rows * (cols / k_weight_group_mxfp8);
    if (fmt == weights::QuantFormat::nvfp4) return rows * (cols / k_weight_group_nvfp4);
    return 0;
}

inline VitMergerLayout plan_vit_merger_weights(weights::QuantFormat format,
                                               const Config& cfg = Config::standard_27l()) {
    VitMergerLayout layout{};
    layout.tower.format = format;
    const bool has_scales = fmt_has_group_scales(format);
    const bool has_row_scales = fmt_has_row_scales(format);
    const bool has_inv_row_scales = fmt_has_inv_row_scales(format);
    const std::size_t hidden = dimension(cfg.hidden);
    const std::size_t patch_dim = dimension(cfg.patch_dim());
    const std::size_t pos_grid = dimension(cfg.pos_grid);
    const std::size_t rope_freqs = dimension(cfg.rope_freqs());
    const std::size_t mlp_pad = dimension(cfg.mlp_dim_pad());
    const std::size_t merged = dimension(cfg.merged_dim());
    const std::size_t llm_hidden = dimension(cfg.llm_hidden);
    const std::size_t num_layers = dimension(cfg.num_layers);

    {
        Bump b = Bump::measure();
        layout.prologue.patch_w = alloc_off(b, product(product(hidden, patch_dim), sizeof(uint16_t)));
        layout.prologue.patch_b = alloc_off(b, product(hidden, sizeof(float)));
        layout.prologue.pos =
            alloc_off(b, product(product(product(pos_grid, pos_grid), hidden), sizeof(float)));
        layout.prologue.inv_freq = alloc_off(b, product(rope_freqs, sizeof(float)));
        layout.tower.prologue_bytes = b.used_bytes(k_align_bytes);
    }
    auto plan_mat_fields = [&](Bump& b, std::size_t rows, std::size_t cols, std::size_t& mw,
                               std::size_t& ms, std::size_t& mrs, std::size_t& mirs) {
        mw = alloc_off(b, matrix_bytes(rows, cols, format));
        ms = has_scales ? alloc_off(b, group_scale_bytes(rows, cols, format)) : 0;
        mrs = has_row_scales ? alloc_off(b, product(rows, sizeof(float))) : 0;
        mirs = has_inv_row_scales ? alloc_off(b, product(rows, sizeof(float))) : 0;
    };
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return alloc_off(b, product(n, sizeof(float))); };
        layout.layer.ln1_w = f32(hidden);
        layout.layer.ln1_b = f32(hidden);
        layout.layer.ln2_w = f32(hidden);
        layout.layer.ln2_b = f32(hidden);
        layout.layer.bqkv = f32(product(3, hidden));
        layout.layer.bo = f32(hidden);
        layout.layer.bfc = f32(mlp_pad);
        layout.layer.bproj = f32(hidden);
        plan_mat_fields(b, product(3, hidden), hidden, layout.layer.wqkv, layout.layer.wqkv_scale,
                        layout.layer.wqkv_row_scale, layout.layer.wqkv_inv_row_scale);
        plan_mat_fields(b, hidden, hidden, layout.layer.wo, layout.layer.wo_scale,
                        layout.layer.wo_row_scale, layout.layer.wo_inv_row_scale);
        plan_mat_fields(b, mlp_pad, hidden, layout.layer.fc, layout.layer.fc_scale,
                        layout.layer.fc_row_scale, layout.layer.fc_inv_row_scale);
        plan_mat_fields(b, hidden, mlp_pad, layout.layer.proj, layout.layer.proj_scale,
                        layout.layer.proj_row_scale, layout.layer.proj_inv_row_scale);
        layout.tower.layer_stride_bytes = b.used_bytes(k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return alloc_off(b, product(n, sizeof(float))); };
        layout.epilogue.post_ln_w = f32(hidden);
        layout.epilogue.post_ln_b = f32(hidden);
        plan_mat_fields(b, merged, merged, layout.epilogue.proj_in, layout.epilogue.proj_in_scale,
                        layout.epilogue.proj_in_row_scale, layout.epilogue.proj_in_inv_row_scale);
        layout.epilogue.proj_in_bias = f32(merged);
        plan_mat_fields(b, llm_hidden, merged, layout.epilogue.proj_out,
                        layout.epilogue.proj_out_scale, layout.epilogue.proj_out_row_scale,
                        layout.epilogue.proj_out_inv_row_scale);
        layout.epilogue.proj_out_bias = f32(llm_hidden);
        layout.tower.epilogue_bytes = b.used_bytes(k_align_bytes);
    }

    layout.tower.finalize(num_layers);
    return layout;
}

inline bool has_merger(const weights::checkpoint::Bundle& bundle, int hidden,
                       const Config& cfg = Config::standard_27l()) {
    return hidden == cfg.llm_hidden &&
           find_first(bundle, {"model.visual.patch_embed.proj.weight",
                               "visual.patch_embed.proj.weight", "v.patch_embd.weight"}) &&
           has_projection(bundle, {"model.visual.merger.linear_fc2.weight",
                                   "visual.merger.linear_fc2.weight", "mm.2.weight"},
                          hidden, cfg.merged_dim());
}

inline std::vector<PromptImage> filter_active_prompt_images(std::span<const PromptImage> images,
                                                            const image::GridSpec& grid,
                                                            int start_pos, int end_pos) {
    std::vector<PromptImage> out;
    for (const PromptImage& img : images) {
        (void)area(img.height_px, img.width_px, 3);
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
        outputs = sum(outputs, m.output_bytes);
        scratch = std::max(scratch, m.scratch_growth_bytes);
        stage = std::max(stage, m.stage_growth_bytes);
        const auto retained = sum(outputs, sum(scratch, stage));
        peak = std::max(peak, sum(retained, m.temporary_bytes));
    }
    return peak;
}

}  // namespace seppia::vision

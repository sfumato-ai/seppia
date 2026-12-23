#pragma once

#include "core/bump.h"
#include "core/checkpoint.h"
#include "seppia/gpu_facts.h"

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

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
    gpu::VisionFormat format = gpu::VisionFormat::auto_pick;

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
    gpu::VisionFormat format = gpu::VisionFormat::bf16;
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

inline std::size_t matrix_bytes(std::size_t rows, std::size_t cols, gpu::VisionFormat fmt) {
    if (fmt == gpu::VisionFormat::bf16) return product(product(rows, cols), 2);
    if (fmt == gpu::VisionFormat::int4 || fmt == gpu::VisionFormat::nvfp4) {
        if (cols % 2) throw std::invalid_argument("vision: odd 4-bit matrix width");
        return product(rows, cols / 2);
    }
    return product(rows, cols);
}

inline const checkpoint::TensorInfo* find_first(
    const checkpoint::Bundle& b, std::initializer_list<std::string_view> names) noexcept {
    for (std::string_view n : names) {
        if (const auto* t = b.find(n)) return t;
    }
    return nullptr;
}

inline bool has_projection(const checkpoint::Bundle& bundle,
                           std::initializer_list<std::string_view> names, int rows, int cols) {
    const auto* tensor = find_first(bundle, names);
    if (!tensor || tensor->shape.size() != 2u) return false;
    const bool reversed = tensor->source_container == weights::Container::gguf;
    return tensor->shape[reversed ? 1 : 0] == rows && tensor->shape[reversed ? 0 : 1] == cols;
}

}  // namespace seppia::models::vision_host

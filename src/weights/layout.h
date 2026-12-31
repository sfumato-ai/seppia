#pragma once

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"
#include "weights/io/wire_type.h"
#include "weights/tile_layout.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace seppia::weights {

inline constexpr std::size_t k_align_bytes = 256;

struct DensePlanes {
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
    std::size_t swizzled_bytes = 0;

    struct Buffers {
        void* data;
        void* scales;
        void* swizzled;
    };

    template <class Alloc>
    Buffers allocate(Alloc&& alloc) const {
        return {alloc(data_bytes), scale_bytes ? alloc(scale_bytes) : nullptr,
                swizzled_bytes ? alloc(swizzled_bytes) : nullptr};
    }

    template <class Heap>
    Buffers bind(Heap& heap) const {
        return allocate([&](std::size_t n) { return heap.alloc(n, k_align_bytes); });
    }

    constexpr std::size_t payload_bytes() const {
        return checked::add(checked::add(data_bytes, scale_bytes), swizzled_bytes);
    }

    std::size_t reserved_bytes() const {
        auto bump = Bump::measure();
        bind(bump);
        return bump.used_bytes(k_align_bytes);
    }
};

inline int add_matrix_rows(int rows, int extra) {
    SEPPIA_CHECK(rows >= 0 && extra >= 0 && extra <= std::numeric_limits<int>::max() - rows,
                 "invalid stacked matrix rows");
    return rows + extra;
}

inline std::size_t matrix_elements(int rows, int cols) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "dense matrix dimensions must be positive");
    SEPPIA_CHECK(static_cast<std::size_t>(rows) <=
                     std::numeric_limits<std::size_t>::max() / sizeof(float) /
                         static_cast<std::size_t>(cols),
                 "dense matrix size overflow");
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
}

template <class Scalar>
inline DensePlanes vector_planes(std::size_t elements) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max() - (k_align_bytes - 1);
    SEPPIA_CHECK(elements <= limit / sizeof(Scalar), "resident tensor byte size overflow");
    return {elements * sizeof(Scalar)};
}

inline DensePlanes row_quant_planes(int rows, int cols) {
    return {matrix_elements(rows, cols), static_cast<std::size_t>(rows) * sizeof(float)};
}

inline DensePlanes split_q8_planes(int rows, int cols) {
    SEPPIA_CHECK((cols % 32) == 0, "q8_0 requires groups of 32");
    const auto elems = matrix_elements(rows, cols);
    return {elems, elems / 32u * sizeof(uint16_t)};
}

inline DensePlanes nvfp4_planes(int rows, int cols) {
    SEPPIA_CHECK((cols % 16) == 0, "nvfp4 requires groups of 16");
    const auto elems = matrix_elements(rows, cols);
    return {elems / 2u, elems / 16u};
}

inline DensePlanes mxfp8_planes(int rows, int cols, bool has_swizzle) {
    SEPPIA_CHECK((cols % 32) == 0, "mxfp8 requires groups of 32");
    const auto elems = matrix_elements(rows, cols);
    return {elems, elems / 32u,
            has_swizzle ? mxfp8_swizzled_scale_bytes(rows, cols) : 0u};
}

constexpr QuantFormat pick_online_format(QuantFormat fmt, const gpu::Facts& facts) noexcept {
    using F = QuantFormat;
    if (fmt == F::mxfp8 && !facts.has_block_scaled_mma) fmt = F::fp8;
    return fmt == F::fp8 && !facts.has_fp8 ? F::int8 : fmt;
}

constexpr QuantFormat pick_head_format(QuantFormat fmt, const gpu::Facts& facts) noexcept {
    using F = QuantFormat;
    return pick_online_format(fmt == F::mxfp8 ? F::fp8 : fmt, facts);
}

constexpr bool can_quantize_mxfp8_rows(int rows, int cols) noexcept {
    return rows >= 32 && cols > 0 && (cols % 32) == 0;
}

inline DensePlanes stacked_float_planes(QuantFormat fmt, int rows, int cols) {
    using F = QuantFormat;
    if (fmt == F::mxfp8 && can_quantize_mxfp8_rows(rows, cols)) {
        return mxfp8_planes(rows, cols, rows >= 64 && (rows % 16) == 0 && cols >= 256);
    }
    if (rows >= 32 && (cols % 16) == 0 && (fmt == F::fp8 || fmt == F::int8)) {
        return row_quant_planes(rows, cols);
    }
    return {matrix_elements(rows, cols) * sizeof(uint16_t)};
}

struct ScaledDenseLayout {
    QuantFormat format;
    DensePlanes planes;
};

inline ScaledDenseLayout folded_projection(int rows, int cols, QuantFormat target,
                                           bool quantized, bool repack_fp8) {
    using F = QuantFormat;
    SEPPIA_CHECK(cols % 32 == 0, "LoRA target requires groups of 32");
    if (quantized) {
        if (repack_fp8 && rows >= 32) return {F::fp8, row_quant_planes(rows, cols)};
        return {F::q8_0, {split_q8_planes(rows, cols).payload_bytes()}};
    }
    const auto planes = stacked_float_planes(target, rows, cols);
    return {planes.scale_bytes ? target : F::bf16, planes};
}

inline std::pair<int, int> fp8_scale_shape(QuantFormat src, int rows, int cols) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "invalid FP8 matrix dimensions");
    if (src == QuantFormat::fp8) return {rows, 1};
    SEPPIA_CHECK(src == QuantFormat::fp8_block, "expected row or block FP8");
    const auto spec = format_spec(src);
    return {math::ceil_div(rows, spec.group_rows), math::ceil_div(cols, spec.qk)};
}

inline std::size_t fp8_scale_count(QuantFormat src, int rows, int cols) {
    const auto [r, c] = fp8_scale_shape(src, rows, cols);
    return checked::mul(r, c);
}

inline ScaledDenseLayout fp8_layout(QuantFormat src, QuantFormat target,
                                    int rows, int cols) {
    if (target == QuantFormat::mxfp8 && can_quantize_mxfp8_rows(rows, cols)) {
        return {target, stacked_float_planes(target, rows, cols)};
    }
    return {src, {matrix_elements(rows, cols), fp8_scale_count(src, rows, cols) * sizeof(float)}};
}

constexpr std::optional<QuantFormat> storage_to_quant_format(Storage s) noexcept {
    switch (s) {
        case Storage::bf16: return QuantFormat::bf16;
        case Storage::q4_0: return QuantFormat::q4_0;
        case Storage::q4_1: return QuantFormat::q4_1;
        case Storage::q5_0: return QuantFormat::q5_0;
        case Storage::q5_1: return QuantFormat::q5_1;
        case Storage::q8_0: return QuantFormat::q8_0;
        case Storage::q2_0: return QuantFormat::q2_0;
        case Storage::q2_k: return QuantFormat::q2_k;
        case Storage::q3_k: return QuantFormat::q3_k;
        case Storage::q4_k: return QuantFormat::q4_k;
        case Storage::q5_k: return QuantFormat::q5_k;
        case Storage::q6_k: return QuantFormat::q6_k;
        case Storage::iq1_s: return QuantFormat::iq1_s;
        case Storage::iq1_m: return QuantFormat::iq1_m;
        case Storage::iq2_xxs: return QuantFormat::iq2_xxs;
        case Storage::iq2_xs: return QuantFormat::iq2_xs;
        case Storage::iq2_s: return QuantFormat::iq2_s;
        case Storage::iq3_xxs: return QuantFormat::iq3_xxs;
        case Storage::iq3_s: return QuantFormat::iq3_s;
        case Storage::iq4_xs: return QuantFormat::iq4_xs;
        case Storage::iq4_nl: return QuantFormat::iq4_nl;
        case Storage::mxfp4: return QuantFormat::mxfp4;
        default: return std::nullopt;
    }
}

constexpr std::optional<QuantFormat> host_embedding_format(Storage s) noexcept {
    if (is_float_storage(s)) return QuantFormat::bf16;
    return storage_to_quant_format(s);
}

struct HostEmbeddingLayout {
    QuantFormat format;
    std::size_t bytes;
};

struct Nvfp4DenseNames {
    std::string weight;
    std::string weight_scale;
    std::string weight_global_scale;
    std::string input_scale;
    bool invert_global = false;
};

template <class HasLinear>
inline std::string output_weight_name(bool gguf, const std::string& hf_prefix,
                                      const std::string& embed, HasLinear has_linear) {
    if (gguf) return has_linear("output.weight") ? "output.weight" : embed;
    if (has_linear("lm_head.weight")) return "lm_head.weight";
    if (!hf_prefix.empty() && has_linear(hf_prefix + "lm_head.weight")) {
        return hf_prefix + "lm_head.weight";
    }
    return embed;
}

struct Nvfp4DenseScales {
    float global_scale = 1.0f;
    float act_scale = 0.0f;
};

struct Nvfp4SwizzleJob {
    const uint8_t* src_scales = nullptr;
    uint8_t* dst_swizzled = nullptr;
    int rows = 0;
    int cols = 0;
};

constexpr float decode_nvfp4_scale(float raw, bool invert_global) noexcept {
    return invert_global ? (1.0f / raw) : raw;
}

constexpr bool should_swizzle_nvfp4_dense(int rows, int cols, float act_scale,
                                          ActMode act_mode,
                                          bool allow_nvfp4_lt) noexcept {
    return allow_nvfp4_lt && act_mode == ActMode::auto_pick && act_scale > 0.0f &&
           rows > 0 && (rows % 16) == 0 && cols > 0 && (cols % 32) == 0;
}

inline ScaledDenseLayout nvfp4_layout(int rows, int cols, float act_scale, bool allow_swizzle,
                                      bool repack_to_fp8 = false) {
    if (repack_to_fp8 && rows >= 32 && cols % 16 == 0) {
        return {QuantFormat::fp8, row_quant_planes(rows, cols)};
    }
    auto planes = nvfp4_planes(rows, cols);
    if (should_swizzle_nvfp4_dense(rows, cols, act_scale, ActMode::auto_pick,
                                   allow_swizzle)) {
        planes.swizzled_bytes = nvfp4_swizzled_scale_bytes(rows, cols);
    }
    return {QuantFormat::nvfp4, planes};
}

inline std::size_t bump_offset(Bump& b, std::size_t bytes,
                               std::size_t align_bytes = k_align_bytes) {
    const std::size_t off = b.used_bytes(align_bytes);
    (void)b.alloc<std::byte>(bytes, align_bytes);
    return off;
}

struct ResolvedLayerFormats {
    std::optional<QuantFormat> wproj;
    std::optional<QuantFormat> wo;
    std::optional<QuantFormat> w13;
    std::optional<QuantFormat> w2;
};

template <typename Fn>
inline Policy resolve_loaded_policy(const Policy& base, std::size_t num_layers,
                                    QuantFormat embed, QuantFormat head,
                                    bool is_embed_host, Fn&& layer_formats) {
    Policy p = base;
    p.wproj.resize(num_layers);
    p.wo.resize(num_layers);
    std::vector<ResolvedLayerFormats> layers(num_layers);
    std::optional<QuantFormat> first_dense;
    std::optional<QuantFormat> first_w13;
    std::optional<QuantFormat> first_w2;
    for (std::size_t i = 0; i < num_layers; ++i) {
        layers[i] = layer_formats(i);
        if (!first_dense && layers[i].wproj) first_dense = layers[i].wproj;
        if (!first_dense && layers[i].wo) first_dense = layers[i].wo;
        if (!first_w13 && layers[i].w13) first_w13 = layers[i].w13;
        if (!first_w2 && layers[i].w2) first_w2 = layers[i].w2;
    }
    const QuantFormat dense_def = first_dense.value_or(QuantFormat::bf16);
    for (std::size_t i = 0; i < num_layers; ++i) {
        p.wproj[i] = layers[i].wproj.value_or(dense_def);
        p.wo[i] = layers[i].wo.value_or(dense_def);
    }
    if (first_w13 || first_w2) {
        p.w13_expert.resize(num_layers);
        p.w2_expert.resize(num_layers);
        const QuantFormat w13_def = first_w13.value_or(*first_w2);
        const QuantFormat w2_def = first_w2.value_or(w13_def);
        for (std::size_t i = 0; i < num_layers; ++i) {
            p.w13_expert[i] = layers[i].w13.value_or(w13_def);
            p.w2_expert[i] = layers[i].w2.value_or(w2_def);
        }
    } else {
        p.w13_expert.clear();
        p.w2_expert.clear();
    }
    p.embed = embed;
    p.head = head;
    p.is_embed_host = is_embed_host;
    return p;
}

}  // namespace seppia::weights

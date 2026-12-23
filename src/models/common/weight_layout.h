#pragma once

#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::model {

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

inline std::span<const int64_t> effective_tensor_shape(const checkpoint::TensorInfo& info,
                                                       std::size_t min_rank = 1) noexcept {
    if (info.source_container == weights::Container::gguf) {
        return weights::squeeze_trailing_ones(info.shape, min_rank);
    }
    return info.shape;
}

inline bool tensor_shape_matches(const checkpoint::TensorInfo& info,
                                 std::span<const int64_t> want_row_major) noexcept {
    const std::span<const int64_t> shape = effective_tensor_shape(info, want_row_major.size());
    if (shape.size() != want_row_major.size()) return false;
    const bool reversed = (info.source_container == weights::Container::gguf);
    const std::size_t rank = want_row_major.size();
    for (std::size_t idx = 0; idx < rank; ++idx) {
        const std::size_t sidx = reversed ? (rank - 1u - idx) : idx;
        if (shape[sidx] != want_row_major[idx]) return false;
    }
    return true;
}

inline bool tensor_shape_matches(const checkpoint::TensorInfo& info,
                                 std::initializer_list<int64_t> want_row_major) noexcept {
    return tensor_shape_matches(info,
                                std::span<const int64_t>(want_row_major.begin(), want_row_major.size()));
}

inline void check_tensor(const checkpoint::TensorInfo& src,
                         std::initializer_list<int64_t> row_major) {
    SEPPIA_CHECK(row_major.size() && tensor_shape_matches(src, row_major),
                 "weight shape mismatch for " + src.name);
    std::size_t rows = 1;
    for (auto it = row_major.begin(); it != row_major.end() - 1; ++it) {
        rows = checked::mul(rows, *it);
    }
    const auto cols = checked::narrow<std::size_t>(row_major.end()[-1]);
    const auto bytes = weights::storage_bytes(src.storage, cols, rows);
    SEPPIA_CHECK(bytes && *bytes && *bytes == src.bytes,
                 "invalid weight block geometry for " + src.name);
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
            has_swizzle ? kernels::dense::mxfp8_swizzled_scale_bytes(rows, cols) : 0u};
}

constexpr weights::DenseFormat resolve_online_format(weights::DenseFormat fmt,
                                                      const gpu::Facts& facts) noexcept {
    using F = weights::DenseFormat;
    if (fmt == F::mxfp8 && !facts.has_block_scaled_mma) fmt = F::fp8;
    return fmt == F::fp8 && !facts.has_fp8 ? F::int8 : fmt;
}

constexpr weights::DenseFormat resolve_head_format(weights::DenseFormat fmt,
                                                    const gpu::Facts& facts) noexcept {
    using F = weights::DenseFormat;
    return resolve_online_format(fmt == F::mxfp8 ? F::fp8 : fmt, facts);
}

constexpr bool can_quantize_mxfp8_rows(int rows, int cols) noexcept {
    return rows >= 32 && cols > 0 && (cols % 32) == 0;
}

inline DensePlanes stacked_float_planes(weights::DenseFormat fmt, int rows, int cols) {
    using F = weights::DenseFormat;
    if (fmt == F::mxfp8 && can_quantize_mxfp8_rows(rows, cols)) {
        return mxfp8_planes(rows, cols, rows >= 64 && (rows % 16) == 0 && cols >= 256);
    }
    if (rows >= 32 && (cols % 16) == 0 && (fmt == F::fp8 || fmt == F::int8)) {
        return row_quant_planes(rows, cols);
    }
    return {matrix_elements(rows, cols) * sizeof(uint16_t)};
}

struct ScaledDenseLayout {
    weights::DenseFormat format;
    DensePlanes planes;
};

// Folded split Q8 data and scales share one allocation.
inline ScaledDenseLayout folded_projection(int rows, int cols, weights::DenseFormat target,
                                            bool quantized, bool repack_fp8) {
    using F = weights::DenseFormat;
    SEPPIA_CHECK(cols % 32 == 0, "LoRA target requires groups of 32");
    if (quantized) {
        if (repack_fp8 && rows >= 32) return {F::fp8, row_quant_planes(rows, cols)};
        return {F::q8_0, {split_q8_planes(rows, cols).payload_bytes()}};
    }
    const auto planes = stacked_float_planes(target, rows, cols);
    return {planes.scale_bytes ? target : F::bf16, planes};
}

inline std::pair<int, int> fp8_scale_shape(weights::DenseFormat src, int rows, int cols) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "invalid FP8 matrix dimensions");
    if (src == weights::DenseFormat::fp8) return {rows, 1};
    SEPPIA_CHECK(src == weights::DenseFormat::fp8_block, "expected row or block FP8");
    const auto spec = weights::dense_spec(src);
    return {math::ceil_div(rows, spec.group_rows), math::ceil_div(cols, spec.qk)};
}

inline std::size_t fp8_scale_count(weights::DenseFormat src, int rows, int cols) {
    const auto [r, c] = fp8_scale_shape(src, rows, cols);
    return checked::mul(r, c);
}

inline ScaledDenseLayout fp8_layout(weights::DenseFormat src, weights::DenseFormat target,
                                     int rows, int cols) {
    if (target == weights::DenseFormat::mxfp8 && can_quantize_mxfp8_rows(rows, cols)) {
        return {target, stacked_float_planes(target, rows, cols)};
    }
    return {src, {matrix_elements(rows, cols), fp8_scale_count(src, rows, cols) * sizeof(float)}};
}

struct Fp8DenseSource {
    weights::DenseFormat format;
    const checkpoint::TensorInfo& scales;

    bool stackable(int rows, int cols) const noexcept {
        return format == weights::DenseFormat::fp8 || (rows % 128 == 0 && cols % 128 == 0);
    }
};

inline std::optional<Fp8DenseSource> detect_fp8_dense(const checkpoint::Bundle& bundle,
                                                      const checkpoint::TensorInfo& weight,
                                                      int rows, int cols) {
    using F = weights::DenseFormat;
    if (weight.storage != weights::Storage::fp8_e4m3) return std::nullopt;
    const auto* scale = bundle.find(weight.name + "_scale_inv");
    const auto fmt = scale ? F::fp8_block : F::fp8;
    if (!scale) scale = bundle.find(weight.name + "_scale");
    if (!scale) return std::nullopt;
    check_tensor(weight, {rows, cols});
    const auto [r, c] = fp8_scale_shape(fmt, rows, cols);
    const auto count = checked::mul(r, c);
    const bool scalar = fmt == F::fp8 && scale->numel() == 1 && scale->shape.size() <= 2;
    const bool grid = tensor_shape_matches(*scale, {r, c}) ||
                      tensor_shape_matches(*scale, {checked::narrow<int64_t>(count)});
    SEPPIA_CHECK(weights::is_float_storage(scale->storage) && (scalar || grid) &&
                     scale->bytes == weights::storage_bytes(scale->storage, scalar ? 1 : count),
                 "FP8 scale shape mismatch for " + weight.name);
    return Fp8DenseSource{fmt, *scale};
}

constexpr std::optional<weights::DenseFormat> storage_to_dense(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::DenseFormat::bf16;
        case weights::Storage::q4_0: return weights::DenseFormat::q4_0;
        case weights::Storage::q4_1: return weights::DenseFormat::q4_1;
        case weights::Storage::q5_0: return weights::DenseFormat::q5_0;
        case weights::Storage::q5_1: return weights::DenseFormat::q5_1;
        case weights::Storage::q8_0: return weights::DenseFormat::q8_0;
        case weights::Storage::q2_0: return weights::DenseFormat::q2_0;
        case weights::Storage::q2_k: return weights::DenseFormat::q2_k;
        case weights::Storage::q3_k: return weights::DenseFormat::q3_k;
        case weights::Storage::q4_k: return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k: return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k: return weights::DenseFormat::q6_k;
        case weights::Storage::iq1_s: return weights::DenseFormat::iq1_s;
        case weights::Storage::iq1_m: return weights::DenseFormat::iq1_m;
        case weights::Storage::iq2_xxs: return weights::DenseFormat::iq2_xxs;
        case weights::Storage::iq2_xs: return weights::DenseFormat::iq2_xs;
        case weights::Storage::iq2_s: return weights::DenseFormat::iq2_s;
        case weights::Storage::iq3_xxs: return weights::DenseFormat::iq3_xxs;
        case weights::Storage::iq3_s: return weights::DenseFormat::iq3_s;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::mxfp4: return weights::DenseFormat::mxfp4;
        default: return std::nullopt;
    }
}

struct QuantizedProjection {
    using Part = std::pair<const checkpoint::TensorInfo*, int>;

    struct Options {
        bool allow_tiles = true;
        bool allow_fp8 = true;
        bool repack_fp8 = false;
        bool allow_raw = true;
    };

    enum class Encoding { raw, split_q8, tiled, fp8 };

    weights::DenseFormat format{};
    int rows = 0;
    int cols = 0;
    std::size_t raw_bytes = 0;
    bool can_repack = false;
    Encoding encoding = Encoding::raw;
    DensePlanes planes{};

    static std::optional<QuantizedProjection> select(std::span<const Part> parts, int cols,
                                                      Options opts) {
        if (parts.empty() || !parts.front().first) return std::nullopt;
        const auto storage = parts.front().first->storage;
        const auto fmt = storage_to_dense(storage);
        if (!fmt || weights::is_float_storage(storage)) return std::nullopt;
        QuantizedProjection layout{};
        layout.format = *fmt;
        layout.cols = cols;
        for (const auto& [t, rows] : parts) {
            if (!t || rows <= 0 || t->storage != storage) return std::nullopt;
            check_tensor(*t, {rows, cols});
            layout.rows = add_matrix_rows(layout.rows, rows);
            layout.raw_bytes = checked::add(layout.raw_bytes, t->bytes);
        }
        const int rows = layout.rows;
        layout.can_repack = opts.allow_fp8 && weights::can_repack_dense_to_fp8(*fmt) &&
                             rows >= 32 && cols >= 16 && cols % 16 == 0;
        const auto tiles = opts.allow_tiles ? kernels::dense::s8tc_matrix_bytes(*fmt, rows, cols) : 0;
        if (layout.can_repack && opts.repack_fp8) {
            layout.encoding = Encoding::fp8;
            layout.planes = row_quant_planes(rows, cols);
        } else if (tiles) {
            layout.encoding = Encoding::tiled;
            layout.planes = {tiles};
        } else if (*fmt == weights::DenseFormat::q8_0) {
            layout.encoding = Encoding::split_q8;
            layout.planes = {layout.raw_bytes};
        } else if (opts.allow_raw) {
            layout.planes = {layout.raw_bytes};
        } else {
            return std::nullopt;
        }
        return layout;
    }

    template <class Loader>
    weights::Dense upload(Loader& loader, std::span<const Part> parts) const {
        if (encoding == Encoding::fp8) return loader.upload_fp8_repack(parts, *this);
        if (encoding == Encoding::tiled) return loader.upload_s8tc(parts, *this);
        if (encoding == Encoding::split_q8) return loader.upload_q8_split(parts, *this);
        auto* dst = static_cast<std::byte*>(planes.bind(loader.heap_).data);
        std::size_t offset = 0;
        for (const auto& part : parts) {
            const auto& t = *part.first;
            loader.queue_slice(t, dst + offset);
            offset += t.bytes;
        }
        return {dst, nullptr, nullptr, nullptr, rows, cols, 0, format};
    }

    template <class Loader>
    static weights::Dense single(Loader& loader, const checkpoint::TensorInfo& src,
                                 int rows, int cols, Options opts) {
        const Part parts[] = {{&src, rows}};
        const auto layout = select(parts, cols, opts);
        SEPPIA_CHECK(layout.has_value(), "unsupported quantized projection " + src.name);
        return layout->upload(loader, parts);
    }

    template <class Loader, class Input>
    static weights::Dense stacked(Loader& loader, std::initializer_list<Input> spec, int cols,
                                  Options opts) {
        std::vector<Part> parts;
        parts.reserve(spec.size());
        for (const auto& p : spec) {
            if (loader.has_lora(p.name)) return {};
            parts.emplace_back(&loader.bundle_.require(p.name), p.rows);
        }
        const auto layout = select(parts, cols, opts);
        return layout ? layout->upload(loader, parts) : weights::Dense{};
    }
};

constexpr std::optional<weights::DenseFormat> host_embedding_format(weights::Storage s) noexcept {
    if (weights::is_float_storage(s)) return weights::DenseFormat::bf16;
    return storage_to_dense(s);
}

struct HostEmbeddingLayout {
    weights::DenseFormat format;
    std::size_t bytes;
};

inline std::optional<HostEmbeddingLayout> host_embedding_layout(const checkpoint::TensorInfo& src,
                                                                 int rows, int cols) {
    const auto fmt = host_embedding_format(src.storage);
    if (!fmt || rows <= 0 || cols <= 0) return std::nullopt;
    const auto elements = matrix_elements(rows, cols);
    check_tensor(src, {rows, cols});
    const auto bytes = weights::is_float_storage(src.storage) ? elements * sizeof(uint16_t)
                                                              : src.bytes;
    return HostEmbeddingLayout{*fmt, bytes};
}

constexpr std::optional<weights::ExpertFormat> storage_to_expert(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::ExpertFormat::bf16;
        case weights::Storage::q4_0: return weights::ExpertFormat::q4_0;
        case weights::Storage::q4_1: return weights::ExpertFormat::q4_1;
        case weights::Storage::q5_0: return weights::ExpertFormat::q5_0;
        case weights::Storage::q5_1: return weights::ExpertFormat::q5_1;
        case weights::Storage::q8_0: return weights::ExpertFormat::q8_0;
        case weights::Storage::q2_0: return weights::ExpertFormat::q2_0;
        case weights::Storage::q2_k: return weights::ExpertFormat::q2_k;
        case weights::Storage::q3_k: return weights::ExpertFormat::q3_k;
        case weights::Storage::q4_k: return weights::ExpertFormat::q4_k;
        case weights::Storage::q5_k: return weights::ExpertFormat::q5_k;
        case weights::Storage::q6_k: return weights::ExpertFormat::q6_k;
        case weights::Storage::iq1_s: return weights::ExpertFormat::iq1_s;
        case weights::Storage::iq1_m: return weights::ExpertFormat::iq1_m;
        case weights::Storage::iq2_xxs: return weights::ExpertFormat::iq2_xxs;
        case weights::Storage::iq2_xs: return weights::ExpertFormat::iq2_xs;
        case weights::Storage::iq2_s: return weights::ExpertFormat::iq2_s;
        case weights::Storage::iq3_xxs: return weights::ExpertFormat::iq3_xxs;
        case weights::Storage::iq3_s: return weights::ExpertFormat::iq3_s;
        case weights::Storage::iq4_xs: return weights::ExpertFormat::iq4_xs;
        case weights::Storage::iq4_nl: return weights::ExpertFormat::iq4_nl;
        case weights::Storage::mxfp4: return weights::ExpertFormat::mxfp4;
        default: return std::nullopt;
    }
}

struct CtNvfp4Names {
    std::string weight_packed;
    std::string weight_scale;
    std::string weight_global_scale;
    std::string input_global_scale;
};

inline std::optional<CtNvfp4Names> detect_ct_nvfp4(const checkpoint::Bundle& bundle,
                                                   std::string_view module_prefix) {
    if (module_prefix.empty()) return std::nullopt;
    std::string base(module_prefix);
    if (base.back() != '.') base.push_back('.');
    CtNvfp4Names names{
        base + "weight_packed",
        base + "weight_scale",
        base + "weight_global_scale",
        {},
    };
    const checkpoint::TensorInfo* packed = bundle.find(names.weight_packed);
    const checkpoint::TensorInfo* scale = bundle.find(names.weight_scale);
    const checkpoint::TensorInfo* global_scale = bundle.find(names.weight_global_scale);
    if (packed == nullptr || scale == nullptr || global_scale == nullptr) return std::nullopt;
    if (packed->storage != weights::Storage::u8 ||
        scale->storage != weights::Storage::fp8_e4m3 ||
        !weights::is_float_storage(global_scale->storage)) {
        return std::nullopt;
    }
    const std::string in_scale_name = base + "input_global_scale";
    if (const checkpoint::TensorInfo* in_scale = bundle.find(in_scale_name);
        in_scale != nullptr && weights::is_float_storage(in_scale->storage)) {
        names.input_global_scale = in_scale_name;
    }
    return names;
}

struct ModelOptNvfp4Names {
    std::string weight;
    std::string weight_scale;
    std::string weight_scale_2;
    std::string input_scale;
};

inline std::optional<ModelOptNvfp4Names> detect_modelopt_nvfp4(const checkpoint::Bundle& bundle,
                                                               std::string_view module_prefix) {
    if (module_prefix.empty()) return std::nullopt;
    std::string base(module_prefix);
    if (base.back() != '.') base.push_back('.');
    ModelOptNvfp4Names names{
        base + "weight",
        base + "weight_scale",
        base + "weight_scale_2",
        {},
    };
    const checkpoint::TensorInfo* packed = bundle.find(names.weight);
    const checkpoint::TensorInfo* scale = bundle.find(names.weight_scale);
    const checkpoint::TensorInfo* scale_2 = bundle.find(names.weight_scale_2);
    if (packed == nullptr || scale == nullptr || scale_2 == nullptr) return std::nullopt;
    if (packed->storage != weights::Storage::u8 ||
        scale->storage != weights::Storage::fp8_e4m3 ||
        !weights::is_float_storage(scale_2->storage)) {
        return std::nullopt;
    }
    const std::string in_scale_name = base + "input_scale";
    if (const checkpoint::TensorInfo* in_scale = bundle.find(in_scale_name);
        in_scale != nullptr && weights::is_float_storage(in_scale->storage)) {
        names.input_scale = in_scale_name;
    }
    return names;
}

struct Nvfp4DenseNames {
    std::string weight;
    std::string weight_scale;
    std::string weight_global_scale;
    std::string input_scale;
    bool invert_global = false;
};

inline std::optional<Nvfp4DenseNames> detect_nvfp4_dense(const checkpoint::Bundle& bundle,
                                                         std::string_view module_prefix) {
    if (auto mo = detect_modelopt_nvfp4(bundle, module_prefix); mo.has_value()) {
        return Nvfp4DenseNames{std::move(mo->weight), std::move(mo->weight_scale),
                               std::move(mo->weight_scale_2), std::move(mo->input_scale), false};
    }
    if (auto ct = detect_ct_nvfp4(bundle, module_prefix); ct.has_value()) {
        return Nvfp4DenseNames{std::move(ct->weight_packed), std::move(ct->weight_scale),
                               std::move(ct->weight_global_scale),
                               std::move(ct->input_global_scale), true};
    }
    return std::nullopt;
}

inline bool has_dense_weight(const checkpoint::Bundle& bundle, std::string_view name) {
    constexpr std::string_view suffix = ".weight";
    if (bundle.contains(name)) return true;
    if (!name.ends_with(suffix)) return false;
    return detect_ct_nvfp4(bundle, name.substr(0, name.size() - suffix.size())).has_value();
}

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
                                          weights::Nvfp4ActMode act_mode,
                                          bool allow_nvfp4_lt) noexcept {
    return allow_nvfp4_lt && act_mode == weights::Nvfp4ActMode::auto_pick && act_scale > 0.0f &&
           rows > 0 && (rows % 16) == 0 && cols > 0 && (cols % 32) == 0;
}

inline float read_scalar_f32(const checkpoint::Bundle& bundle, std::string_view name) {
    const checkpoint::TensorInfo& ti = bundle.require(name);
    SEPPIA_CHECK(weights::is_float_storage(ti.storage),
                 "weight_layout: scalar tensor is not float storage: " + std::string(name));
    const std::span<const int64_t> shape = effective_tensor_shape(ti, 0);
    SEPPIA_CHECK(shape.empty() || (shape.size() == 1 && shape[0] == 1),
                 "weight_layout: expected 0D or [1] scalar tensor: " + std::string(name));
    const std::vector<float> vals = bundle.read_f32(name);
    SEPPIA_CHECK(vals.size() == 1 && std::isfinite(vals[0]),
                 "weight_layout: invalid scalar value in " + std::string(name));
    return vals[0];
}

inline float read_nvfp4_input_scale(const checkpoint::Bundle& bundle, std::string_view name,
                                    bool invert_global) {
    if (name.empty()) return 0.0f;
    const float raw_in = read_scalar_f32(bundle, name);
    SEPPIA_CHECK(raw_in >= 0.0f,
                 "weight_layout: nvfp4 input scale must be >= 0: " + std::string(name));
    if (raw_in == 0.0f) return 0.0f;
    const float decoded = decode_nvfp4_scale(raw_in, invert_global);
    SEPPIA_CHECK(std::isfinite(decoded) && decoded > 0.0f && std::isfinite(1.0f / decoded),
                 "weight_layout: nvfp4 decoded input scale must be finite and invertible: " +
                     std::string(name));
    return decoded;
}

inline Nvfp4DenseScales read_nvfp4_dense_scales(const checkpoint::Bundle& bundle,
                                                const Nvfp4DenseNames& names) {
    const float raw_w = read_scalar_f32(bundle, names.weight_global_scale);
    SEPPIA_CHECK(raw_w > 0.0f,
                 "weight_layout: nvfp4 global scale must be > 0: " + names.weight_global_scale);
    Nvfp4DenseScales out{};
    out.global_scale = decode_nvfp4_scale(raw_w, names.invert_global);
    SEPPIA_CHECK(std::isfinite(out.global_scale) && out.global_scale > 0.0f,
                 "weight_layout: nvfp4 decoded global scale must be finite and > 0: " +
                     names.weight_global_scale);
    out.act_scale = read_nvfp4_input_scale(bundle, names.input_scale, names.invert_global);
    return out;
}

inline ScaledDenseLayout nvfp4_layout(int rows, int cols, float act_scale, bool allow_swizzle,
                                      bool repack_to_fp8 = false) {
    if (repack_to_fp8 && rows >= 32 && cols % 16 == 0) {
        return {weights::DenseFormat::fp8, row_quant_planes(rows, cols)};
    }
    auto planes = nvfp4_planes(rows, cols);
    if (should_swizzle_nvfp4_dense(rows, cols, act_scale, weights::Nvfp4ActMode::auto_pick,
                                    allow_swizzle)) {
        planes.swizzled_bytes = kernels::dense::nvfp4_swizzled_scale_bytes(rows, cols);
    }
    return {weights::DenseFormat::nvfp4, planes};
}

struct Nvfp4DenseSource {
    const checkpoint::TensorInfo& packed;
    const checkpoint::TensorInfo& scales;
    Nvfp4DenseScales factors;

    template <class Queue>
    weights::Dense upload(int rows, int cols, DensePlanes::Buffers dst,
                          std::vector<Nvfp4SwizzleJob>& pending, Queue&& queue) const {
        queue(packed, dst.data);
        queue(scales, dst.scales);
        weights::Dense out{dst.data, dst.scales, nullptr, nullptr, rows, cols, 0,
                           weights::DenseFormat::nvfp4};
        out.global_scale = factors.global_scale;
        out.act_scale = factors.act_scale;
        if (dst.swizzled) {
            out.swizzled_scales = dst.swizzled;
            pending.push_back({static_cast<const uint8_t*>(dst.scales),
                               static_cast<uint8_t*>(dst.swizzled), rows, cols});
        }
        return out;
    }
};

inline Nvfp4DenseSource read_nvfp4_dense_source(const checkpoint::Bundle& bundle,
                                                 const Nvfp4DenseNames& names,
                                                 int rows, int cols) {
    const auto& packed = bundle.require(names.weight);
    const auto& scales = bundle.require(names.weight_scale);
    SEPPIA_CHECK(cols > 0 && cols % 16 == 0 && packed.storage == weights::Storage::u8 &&
                     scales.storage == weights::Storage::fp8_e4m3,
                 "invalid NVFP4 encoding for " + names.weight);
    check_tensor(packed, {rows, cols / 2});
    check_tensor(scales, {rows, cols / 16});
    return {packed, scales, read_nvfp4_dense_scales(bundle, names)};
}

inline std::vector<uint64_t> gguf_u64_array(const gguf::File& file, std::string_view key) {
    std::vector<uint64_t> out;
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return out;
    if (const auto* v_u64 = std::get_if<std::vector<uint64_t>>(&arr->data)) {
        out = *v_u64;
    } else if (const auto* v_i64 = std::get_if<std::vector<int64_t>>(&arr->data)) {
        out.reserve(v_i64->size());
        for (int64_t x : *v_i64) out.push_back(static_cast<uint64_t>(x));
    } else if (const auto* v_u32 = std::get_if<std::vector<uint32_t>>(&arr->data)) {
        out.assign(v_u32->begin(), v_u32->end());
    } else if (const auto* v_i32 = std::get_if<std::vector<int32_t>>(&arr->data)) {
        out.reserve(v_i32->size());
        for (int32_t x : *v_i32) out.push_back(static_cast<uint64_t>(x));
    }
    return out;
}

inline std::size_t bump_offset(Bump& b, std::size_t bytes,
                               std::size_t align_bytes = k_align_bytes) {
    const std::size_t off = b.used_bytes(align_bytes);
    (void)b.alloc<std::byte>(bytes, align_bytes);
    return off;
}

struct ResolvedLayerFormats {
    std::optional<weights::DenseFormat> wproj;
    std::optional<weights::DenseFormat> wo;
    std::optional<weights::ExpertFormat> w13;
    std::optional<weights::ExpertFormat> w2;
};

template <typename Fn>
inline weights::Policy resolve_loaded_policy(const weights::Policy& base, std::size_t num_layers,
                                             weights::DenseFormat embed, weights::DenseFormat head,
                                             bool is_embed_host, Fn&& layer_formats) {
    weights::Policy p = base;
    p.wproj.resize(num_layers);
    p.wo.resize(num_layers);
    p.w13_expert.resize(num_layers);
    p.w2_expert.resize(num_layers);
    std::vector<ResolvedLayerFormats> layers(num_layers);
    std::optional<weights::DenseFormat> first_dense;
    std::optional<weights::ExpertFormat> first_w13;
    std::optional<weights::ExpertFormat> first_w2;
    for (std::size_t i = 0; i < num_layers; ++i) {
        layers[i] = layer_formats(i);
        if (!first_dense && layers[i].wproj) first_dense = layers[i].wproj;
        if (!first_dense && layers[i].wo) first_dense = layers[i].wo;
        if (!first_w13 && layers[i].w13) {
            first_w13 = layers[i].w13;
            first_w2 = layers[i].w2;
        }
    }
    const weights::DenseFormat dense_def = first_dense.value_or(weights::DenseFormat::bf16);
    const weights::ExpertFormat w13_def = first_w13.value_or(weights::ExpertFormat::bf16);
    const weights::ExpertFormat w2_def = first_w2.value_or(w13_def);
    for (std::size_t i = 0; i < num_layers; ++i) {
        p.wproj[i] = layers[i].wproj.value_or(dense_def);
        p.wo[i] = layers[i].wo.value_or(dense_def);
        p.w13_expert[i] = layers[i].w13.value_or(w13_def);
        p.w2_expert[i] = layers[i].w2.value_or(w2_def);
    }
    p.embed = embed;
    p.head = head;
    p.is_embed_host = is_embed_host;
    return p;
}

}

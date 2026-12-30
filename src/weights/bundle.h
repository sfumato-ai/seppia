#pragma once

#include "core/check.h"
#include "core/checked.h"
#include "seppia/weights.h"
#include "weights/exl3.h"
#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"
#include "weights/layout.h"
#include "weights/nvfp4_reorder.h"
#include "weights/tile_layout.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::weights {

inline std::span<const int64_t> effective_tensor_shape(const checkpoint::TensorInfo& info,
                                                       std::size_t min_rank = 1) noexcept {
    if (info.source_container == Container::gguf) {
        return squeeze_trailing_ones(info.shape, min_rank);
    }
    return info.shape;
}

inline bool tensor_shape_matches(const checkpoint::TensorInfo& info,
                                 std::span<const int64_t> want_row_major) noexcept {
    const std::span<const int64_t> shape = effective_tensor_shape(info, want_row_major.size());
    if (shape.size() != want_row_major.size()) return false;
    const bool reversed = (info.source_container == Container::gguf);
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
    const auto bytes = storage_bytes(src.storage, cols, rows);
    SEPPIA_CHECK(bytes && *bytes && *bytes == src.bytes,
                 "invalid weight block geometry for " + src.name);
}

struct Fp8DenseSource {
    QuantFormat format;
    const checkpoint::TensorInfo& scales;

    bool stackable(int rows, int cols) const noexcept {
        return format == QuantFormat::fp8 || (rows % 128 == 0 && cols % 128 == 0);
    }
};

inline std::optional<Fp8DenseSource> probe_fp8_dense(const checkpoint::Bundle& bundle,
                                                     const checkpoint::TensorInfo& weight,
                                                     int rows, int cols) {
    using F = QuantFormat;
    if (weight.storage != Storage::fp8_e4m3) return std::nullopt;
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
    SEPPIA_CHECK(is_float_storage(scale->storage) && (scalar || grid) &&
                     scale->bytes == storage_bytes(scale->storage, scalar ? 1 : count),
                 "FP8 scale shape mismatch for " + weight.name);
    return Fp8DenseSource{fmt, *scale};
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

    QuantFormat format{};
    int rows = 0;
    int cols = 0;
    std::size_t raw_bytes = 0;
    bool can_repack = false;
    Encoding encoding = Encoding::raw;
    DensePlanes planes{};

    static std::optional<QuantizedProjection> pick(std::span<const Part> parts, int cols,
                                                   Options opts) {
        if (parts.empty() || !parts.front().first) return std::nullopt;
        const auto storage = parts.front().first->storage;
        const auto fmt = storage_to_quant_format(storage);
        if (!fmt || is_float_storage(storage)) return std::nullopt;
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
        layout.can_repack = opts.allow_fp8 && can_repack_dense_to_fp8(*fmt) &&
                            rows >= 32 && cols >= 16 && cols % 16 == 0;
        const auto tiles = opts.allow_tiles ? s8tc_matrix_bytes(*fmt, rows, cols) : 0;
        if (layout.can_repack && opts.repack_fp8) {
            layout.encoding = Encoding::fp8;
            layout.planes = row_quant_planes(rows, cols);
        } else if (tiles) {
            layout.encoding = Encoding::tiled;
            layout.planes = {tiles};
        } else if (*fmt == QuantFormat::q8_0) {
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
    Dense upload(Loader& loader, std::span<const Part> parts) const {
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
    static Dense single(Loader& loader, const checkpoint::TensorInfo& src,
                        int rows, int cols, Options opts) {
        const Part parts[] = {{&src, rows}};
        const auto layout = pick(parts, cols, opts);
        SEPPIA_CHECK(layout.has_value(), "unsupported quantized projection " + src.name);
        return layout->upload(loader, parts);
    }

    template <class Loader, class Input>
    static Dense stacked(Loader& loader, std::initializer_list<Input> spec, int cols,
                         Options opts) {
        std::vector<Part> parts;
        parts.reserve(spec.size());
        for (const auto& p : spec) {
            if (loader.has_lora(p.name)) return {};
            parts.emplace_back(&loader.bundle_.require(p.name), p.rows);
        }
        const auto layout = pick(parts, cols, opts);
        return layout ? layout->upload(loader, parts) : Dense{};
    }
};

inline std::optional<HostEmbeddingLayout> host_embedding_layout(const checkpoint::TensorInfo& src,
                                                                int rows, int cols) {
    const auto fmt = host_embedding_format(src.storage);
    if (!fmt || rows <= 0 || cols <= 0) return std::nullopt;
    const auto elements = matrix_elements(rows, cols);
    check_tensor(src, {rows, cols});
    const auto bytes = is_float_storage(src.storage) ? elements * sizeof(uint16_t)
                                                     : src.bytes;
    return HostEmbeddingLayout{*fmt, bytes};
}

inline std::optional<Nvfp4DenseNames> probe_ct_nvfp4(const checkpoint::Bundle& bundle,
                                                     std::string_view module_prefix) {
    if (module_prefix.empty()) return std::nullopt;
    std::string base(module_prefix);
    if (base.back() != '.') base.push_back('.');
    Nvfp4DenseNames names{
        base + "weight_packed",
        base + "weight_scale",
        base + "weight_global_scale",
        {},
        true,
    };
    const checkpoint::TensorInfo* packed = bundle.find(names.weight);
    const checkpoint::TensorInfo* scale = bundle.find(names.weight_scale);
    const checkpoint::TensorInfo* global_scale = bundle.find(names.weight_global_scale);
    if (packed == nullptr || scale == nullptr || global_scale == nullptr) return std::nullopt;
    if (packed->storage != Storage::u8 || scale->storage != Storage::fp8_e4m3 ||
        !is_float_storage(global_scale->storage)) {
        return std::nullopt;
    }
    const std::string in_scale_name = base + "input_global_scale";
    if (const checkpoint::TensorInfo* in_scale = bundle.find(in_scale_name);
        in_scale != nullptr && is_float_storage(in_scale->storage)) {
        names.input_scale = in_scale_name;
    }
    return names;
}

inline std::optional<Nvfp4DenseNames> probe_modelopt_nvfp4(const checkpoint::Bundle& bundle,
                                                           std::string_view module_prefix) {
    if (module_prefix.empty()) return std::nullopt;
    std::string base(module_prefix);
    if (base.back() != '.') base.push_back('.');
    Nvfp4DenseNames names{
        base + "weight",
        base + "weight_scale",
        base + "weight_scale_2",
        {},
        false,
    };
    const checkpoint::TensorInfo* packed = bundle.find(names.weight);
    const checkpoint::TensorInfo* scale = bundle.find(names.weight_scale);
    const checkpoint::TensorInfo* scale_2 = bundle.find(names.weight_global_scale);
    if (packed == nullptr || scale == nullptr || scale_2 == nullptr) return std::nullopt;
    if (packed->storage != Storage::u8 || scale->storage != Storage::fp8_e4m3 ||
        !is_float_storage(scale_2->storage)) {
        return std::nullopt;
    }
    const std::string in_scale_name = base + "input_scale";
    if (const checkpoint::TensorInfo* in_scale = bundle.find(in_scale_name);
        in_scale != nullptr && is_float_storage(in_scale->storage)) {
        names.input_scale = in_scale_name;
    }
    return names;
}

inline std::optional<Nvfp4DenseNames> probe_nvfp4_dense(const checkpoint::Bundle& bundle,
                                                        std::string_view module_prefix) {
    if (auto mo = probe_modelopt_nvfp4(bundle, module_prefix); mo.has_value()) return mo;
    return probe_ct_nvfp4(bundle, module_prefix);
}

inline std::string_view strip_weight_suffix(std::string_view name) noexcept {
    constexpr std::string_view k_suffix = ".weight";
    return (name.size() > k_suffix.size() && name.ends_with(k_suffix))
               ? name.substr(0, name.size() - k_suffix.size())
               : name;
}

inline bool has_weight_stem(const checkpoint::Bundle& bundle, std::string_view name_or_stem) {
    if (name_or_stem.empty()) return false;
    if (bundle.contains(name_or_stem)) return true;
    const std::string_view stem = strip_weight_suffix(name_or_stem);
    if (stem == name_or_stem && bundle.contains(std::string(stem) + ".weight")) return true;
    if (bundle.container() == Container::gguf) return false;
    return probe_ct_nvfp4(bundle, stem).has_value() || has_exl3_module(bundle, stem);
}

inline std::string probe_hf_prefix(const checkpoint::Bundle& bundle) {
    if (bundle.container() == Container::gguf) return {};
    if (has_weight_stem(bundle, "model.language_model.embed_tokens.weight") ||
        bundle.contains("model.language_model.layers.0.input_layernorm.weight")) {
        return "model.language_model.";
    }
    if (has_weight_stem(bundle, "model.embed_tokens.weight") ||
        bundle.contains("model.layers.0.input_layernorm.weight")) {
        return "model.";
    }
    return {};
}

inline float read_scalar_f32(const checkpoint::Bundle& bundle, std::string_view name) {
    const checkpoint::TensorInfo& ti = bundle.require(name);
    SEPPIA_CHECK(is_float_storage(ti.storage),
                 "weights::bundle: scalar tensor is not float storage: " + std::string(name));
    const std::span<const int64_t> shape = effective_tensor_shape(ti, 0);
    SEPPIA_CHECK(shape.empty() || (shape.size() == 1 && shape[0] == 1),
                 "weights::bundle: expected 0D or [1] scalar tensor: " + std::string(name));
    const std::vector<float> vals = bundle.read_f32(name);
    SEPPIA_CHECK(vals.size() == 1 && std::isfinite(vals[0]),
                 "weights::bundle: invalid scalar value in " + std::string(name));
    return vals[0];
}

inline float read_nvfp4_input_scale(const checkpoint::Bundle& bundle, std::string_view name,
                                    bool invert_global) {
    if (name.empty()) return 0.0f;
    const float raw_in = read_scalar_f32(bundle, name);
    SEPPIA_CHECK(raw_in >= 0.0f,
                 "weights::bundle: nvfp4 input scale must be >= 0: " + std::string(name));
    if (raw_in == 0.0f) return 0.0f;
    const float decoded = decode_nvfp4_scale(raw_in, invert_global);
    SEPPIA_CHECK(std::isfinite(decoded) && decoded > 0.0f && std::isfinite(1.0f / decoded),
                 "weights::bundle: nvfp4 decoded input scale must be finite and invertible: " +
                     std::string(name));
    return decoded;
}

inline Nvfp4DenseScales read_nvfp4_dense_scales(const checkpoint::Bundle& bundle,
                                                const Nvfp4DenseNames& names) {
    const float raw_w = read_scalar_f32(bundle, names.weight_global_scale);
    SEPPIA_CHECK(raw_w > 0.0f,
                 "weights::bundle: nvfp4 global scale must be > 0: " + names.weight_global_scale);
    Nvfp4DenseScales out{};
    out.global_scale = decode_nvfp4_scale(raw_w, names.invert_global);
    SEPPIA_CHECK(std::isfinite(out.global_scale) && out.global_scale > 0.0f,
                 "weights::bundle: nvfp4 decoded global scale must be finite and > 0: " +
                     names.weight_global_scale);
    out.act_scale = read_nvfp4_input_scale(bundle, names.input_scale, names.invert_global);
    return out;
}

struct Nvfp4DenseSource {
    const checkpoint::TensorInfo& packed;
    const checkpoint::TensorInfo& scales;
    Nvfp4DenseScales factors;

    template <class Queue>
    Dense upload(int rows, int cols, DensePlanes::Buffers dst,
                 std::vector<Nvfp4SwizzleJob>& pending, Queue&& queue) const {
        queue(packed, dst.data);
        queue(scales, dst.scales);
        Dense out{dst.data, dst.scales, nullptr, nullptr, rows, cols, 0,
                  QuantFormat::nvfp4};
        out.global_scale = factors.global_scale;
        out.act.scale = factors.act_scale;
        if (factors.act_scale <= 0.0f) {
            out.act.decode = ActMode::a16;
            out.act.prefill = ActMode::a16;
        }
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
    SEPPIA_CHECK(cols > 0 && cols % 16 == 0 && packed.storage == Storage::u8 &&
                     scales.storage == Storage::fp8_e4m3,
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

bool has_modelopt_nvfp4_experts(const checkpoint::Bundle& bundle, std::string_view experts_prefix);
float read_gguf_nvfp4_dense_scale(const checkpoint::Bundle& bundle, std::string_view weight_name);
std::vector<float> read_gguf_nvfp4_expert_scales(const checkpoint::Bundle& bundle,
                                                 std::string_view weight_name, int num_experts,
                                                 bool required = false);
std::vector<float> read_tensor_f32(const checkpoint::Bundle& bundle,
                                   const checkpoint::TensorInfo& info,
                                   float global_scale = 1.0f);
std::vector<float> read_tensor_f32(const checkpoint::Bundle& bundle,
                                   std::string_view name,
                                   float global_scale = 1.0f);
std::vector<float> read_norm_f32(const checkpoint::Bundle& bundle, std::string_view name,
                                 std::size_t count, bool add_one);

}  // namespace seppia::weights

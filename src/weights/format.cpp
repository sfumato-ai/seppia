#include "seppia/weights.h"

#include "core/checked.h"
#include "core/convert.h"
#include "weights/io/wire_type.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace seppia::weights {
namespace {

constexpr std::optional<std::size_t> dense_row_bytes(const Dense& w,
                                                     const FormatSpec& spec) noexcept {
    if (w.format == QuantFormat::q8_0 && w.scales != nullptr) {
        if ((w.cols % 32) != 0) return std::nullopt;
        return static_cast<std::size_t>(w.cols);
    }
    if (has_cap(spec.caps, QuantCap::dense_tail_cols)) {
        if ((w.cols % 16) != 0) return std::nullopt;
        return static_cast<std::size_t>(w.cols);
    }
    if (spec.qk <= 0 || (w.cols % spec.qk) != 0) return std::nullopt;
    return checked::try_mul_bytes(static_cast<std::size_t>(w.cols / spec.qk), spec.block_bytes);
}

constexpr std::optional<std::size_t> dense_scale_row_bytes(const Dense& w) noexcept {
    if (w.format == QuantFormat::int4) {
        if (w.group_elems != 128 && w.group_elems != 32) return std::nullopt;
        return static_cast<std::size_t>(w.cols / w.group_elems) * sizeof(uint16_t);
    }
    if (w.format == QuantFormat::q8_0) {
        return static_cast<std::size_t>(w.cols / 32) * sizeof(uint16_t);
    }
    const FormatSpec s = format_spec(w.format);
    if (s.scale_elem_bytes == 0 || s.scale_row_div == 0) return std::nullopt;
    if (s.scale_col_div == 0) return static_cast<std::size_t>(s.scale_elem_bytes);
    const std::size_t div = s.scale_col_div;
    return ((static_cast<std::size_t>(w.cols) + div - 1u) / div) * s.scale_elem_bytes;
}

}  // namespace

std::optional<Dense> slice_rows(const Dense& w, int row_off, int rows,
                                bool allow_null_data) noexcept {
    if ((!allow_null_data && w.data == nullptr) || row_off < 0 || rows <= 0 || w.rows <= 0 ||
        w.cols <= 0 || row_off > w.rows - rows || w.row_map != nullptr || w.strip_map != nullptr ||
        w.format == QuantFormat::exl3 || !has_cap(w.format, QuantCap::dense)) {
        return std::nullopt;
    }
    const FormatSpec spec = format_spec(w.format);
    Dense out = w;
    out.rows = rows;
    out.swizzled_scales = nullptr;

    if (w.layout == DenseLayout::s8tc_16x32) {
        if (w.scales != nullptr || w.zeros != nullptr || w.group_elems != 0 ||
            spec.dense_s8tc_tile_bytes == 0 || (w.cols % 32) != 0 || (w.cols % spec.qk) != 0 ||
            (row_off % 16) != 0 || (rows % 16) != 0) {
            return std::nullopt;
        }
        const auto row_tile_bytes = checked::try_mul_bytes(
            static_cast<std::size_t>(w.cols / 32), spec.dense_s8tc_tile_bytes);
        if (!row_tile_bytes.has_value()) return std::nullopt;
        const auto data_off_bytes =
            checked::try_mul_bytes(static_cast<std::size_t>(row_off / 16), *row_tile_bytes);
        if (!data_off_bytes.has_value()) return std::nullopt;
        if (w.data != nullptr) out.data = static_cast<const uint8_t*>(w.data) + *data_off_bytes;
        return out;
    }
    if (w.layout != DenseLayout::row_major || spec.block_bytes == 0) return std::nullopt;
    if (spec.group_rows > 1 && (row_off % spec.group_rows) != 0) return std::nullopt;
    if (w.format == QuantFormat::int4) {
        if ((w.group_elems != 128 && w.group_elems != 32) ||
            (w.zeros != nullptr && w.group_elems != 128)) {
            return std::nullopt;
        }
    } else if (w.group_elems != 0 || w.zeros != nullptr) {
        return std::nullopt;
    }
    if (w.data != nullptr && spec.needs_scales && w.scales == nullptr) return std::nullopt;
    if (!spec.needs_scales && w.format != QuantFormat::q8_0 && w.scales != nullptr) {
        return std::nullopt;
    }

    const auto row_bytes = dense_row_bytes(w, spec);
    if (!row_bytes.has_value()) return std::nullopt;
    const auto data_off_bytes =
        checked::try_mul_bytes(static_cast<std::size_t>(row_off), *row_bytes);
    if (!data_off_bytes.has_value()) return std::nullopt;
    if (w.data != nullptr) out.data = static_cast<const uint8_t*>(w.data) + *data_off_bytes;

    if (w.scales != nullptr) {
        const auto scale_row_bytes = dense_scale_row_bytes(w);
        if (!scale_row_bytes.has_value()) return std::nullopt;
        const auto scale_off_bytes = checked::try_mul_bytes(
            static_cast<std::size_t>(row_off / spec.group_rows), *scale_row_bytes);
        if (!scale_off_bytes.has_value()) return std::nullopt;
        out.scales = static_cast<const uint8_t*>(w.scales) + *scale_off_bytes;
    }
    if (w.zeros != nullptr) {
        const std::size_t zero_row_bytes = (static_cast<std::size_t>(w.cols / 128) + 1u) / 2u;
        const auto zero_off_bytes =
            checked::try_mul_bytes(static_cast<std::size_t>(row_off), zero_row_bytes);
        if (!zero_off_bytes.has_value()) return std::nullopt;
        out.zeros = static_cast<const uint8_t*>(w.zeros) + *zero_off_bytes;
    }
    if ((w.format == QuantFormat::mxfp8 || w.format == QuantFormat::nvfp4) &&
        w.swizzled_scales != nullptr && (row_off % 128) == 0 && (rows % 128) == 0) {
        const std::size_t grp = (w.format == QuantFormat::nvfp4) ? 16u : 32u;
        const std::size_t sf_col_tiles = (static_cast<std::size_t>(w.cols) / grp + 3u) / 4u;
        const auto tile_row_bytes = checked::try_mul_bytes(sf_col_tiles, std::size_t{512});
        if (!tile_row_bytes.has_value()) return std::nullopt;
        const auto swizzled_off_bytes =
            checked::try_mul_bytes(static_cast<std::size_t>(row_off / 128), *tile_row_bytes);
        if (!swizzled_off_bytes.has_value()) return std::nullopt;
        out.swizzled_scales = static_cast<const uint8_t*>(w.swizzled_scales) + *swizzled_off_bytes;
    }
    return out;
}

void validate_dense(const Dense& w, int expected_k, bool allow_row_map) {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) {
        throw std::runtime_error("weights::validate_dense: empty weight matrix");
    }
    if (!has_cap(w.format, QuantCap::dense)) {
        throw std::runtime_error("weights::validate_dense: unsupported dense format");
    }
    if (expected_k > 0 && w.cols != expected_k) {
        throw std::runtime_error("weights::validate_dense: unexpected weight cols");
    }
    if (!allow_row_map && w.row_map != nullptr) {
        throw std::runtime_error("weights::validate_dense: row_map not supported");
    }
    if (!std::isfinite(w.global_scale) || w.global_scale <= 0.0f) {
        throw std::runtime_error("weights::validate_dense: global_scale must be finite and > 0");
    }
    if (w.format != QuantFormat::nvfp4 && w.global_scale != 1.0f) {
        throw std::runtime_error("weights::validate_dense: global_scale != 1 only valid for nvfp4");
    }
    if (!std::isfinite(w.act.scale) || w.act.scale < 0.0f) {
        throw std::runtime_error("weights::validate_dense: act.scale must be finite and >= 0");
    }
    if (w.format != QuantFormat::nvfp4 &&
        (w.act.decode != ActMode::auto_pick || w.act.prefill != ActMode::auto_pick ||
         w.act.scale != 0.0f)) {
        throw std::runtime_error(
            "weights::validate_dense: act config override only valid for nvfp4");
    }
    const FormatSpec spec = format_spec(w.format);
    if (w.layout == DenseLayout::s8tc_16x32) {
        if (spec.dense_s8tc_tile_bytes == 0 || (w.cols % spec.qk) != 0 || (w.cols % 32) != 0 ||
            w.scales != nullptr) {
            throw std::runtime_error("weights::validate_dense: invalid s8tc_16x32 descriptor");
        }
        return;
    }
    if (w.format == QuantFormat::bf16) {
        if (w.scales != nullptr || (w.cols % 8) != 0) {
            throw std::runtime_error("weights::validate_dense: bf16 bad layout");
        }
        return;
    }
    if (w.format == QuantFormat::fp8 || w.format == QuantFormat::int8) {
        if (w.scales == nullptr || (w.cols % 16) != 0) {
            throw std::runtime_error("weights::validate_dense: fp8/int8 bad layout");
        }
        return;
    }
    if (w.format == QuantFormat::int4) {
        if (w.group_elems != 128 || w.scales == nullptr || (w.cols % 128) != 0) {
            throw std::runtime_error("weights::validate_dense: int4 requires group_elems=128");
        }
        return;
    }
    if (w.format == QuantFormat::exl3) {
        if (w.scales == nullptr || w.zeros == nullptr || w.group_elems != 128 ||
            (w.rows % 128) != 0 || (w.cols % 128) != 0 || w.row_map != nullptr) {
            throw std::runtime_error("weights::validate_dense: invalid exl3 descriptor");
        }
        return;
    }
    if (has_cap(spec.caps, QuantCap::dense_tail_cols)) {
        if (w.scales == nullptr || (w.cols % 16) != 0) {
            throw std::runtime_error("weights::validate_dense: block-scaled format bad layout");
        }
        return;
    }
    if ((w.cols % spec.qk) != 0) {
        throw std::runtime_error("weights::validate_dense: cols not aligned to qk");
    }
    if (spec.needs_scales) {
        if (w.scales == nullptr) {
            throw std::runtime_error("weights::validate_dense: missing required scales");
        }
    } else if (w.format != QuantFormat::q8_0 && w.scales != nullptr) {
        throw std::runtime_error("weights::validate_dense: unexpected scales pointer");
    }
}

void validate_expert(const Expert& e, int hidden, int inter, int experts, int top_k) {
    if (e.w13 == nullptr || e.w2 == nullptr) {
        throw std::runtime_error("weights::validate_expert: null expert weight pointer");
    }
    if (hidden <= 0 || inter <= 0 || experts <= 0 || top_k <= 0 || top_k > experts) {
        throw std::runtime_error("weights::validate_expert: invalid shape");
    }
    const auto check_role = [](QuantFormat fmt, ExpertLayout layout, const void* scales,
                               GateUpLayout gu, bool is_w13, int rows, int cols, int inter_dim) {
        if (!has_cap(fmt, QuantCap::expert)) {
            throw std::runtime_error("weights::validate_expert: unsupported expert format");
        }
        const FormatSpec spec = format_spec(fmt);
        if (spec.needs_scales && scales == nullptr && fmt != QuantFormat::exl3) {
            throw std::runtime_error("weights::validate_expert: missing required expert scales");
        }
        if (fmt == QuantFormat::fp8_block) {
            if ((rows % 128) != 0 || (cols % 128) != 0) {
                throw std::runtime_error(
                    "weights::validate_expert: fp8_block requires 128-aligned dims");
            }
            if (is_w13 && (gu != GateUpLayout::split || (inter_dim % 128) != 0)) {
                throw std::runtime_error(
                    "weights::validate_expert: fp8_block w13 requires split layout");
            }
        } else if (fmt == QuantFormat::mxfp8_block32) {
            if ((rows % 32) != 0 || (cols % 32) != 0) {
                throw std::runtime_error(
                    "weights::validate_expert: mxfp8_block32 requires 32-aligned dims");
            }
            if (is_w13 && (gu != GateUpLayout::split || (inter_dim % 32) != 0)) {
                throw std::runtime_error(
                    "weights::validate_expert: mxfp8_block32 w13 requires split layout");
            }
        } else if (spec.qk > 1 && (cols % spec.qk) != 0) {
            throw std::runtime_error("weights::validate_expert: cols not aligned to qk");
        }
        if (layout == ExpertLayout::s8tc_16x256) {
            if (spec.moe_s8tc_tile_bytes == 0 || (rows % 16) != 0 || (cols % 256) != 0) {
                throw std::runtime_error("weights::validate_expert: invalid s8tc_16x256 layout");
            }
            if (is_w13 && gu == GateUpLayout::split && (inter_dim % 16) != 0) {
                throw std::runtime_error(
                    "weights::validate_expert: split s8tc w13 requires inter % 16 == 0");
            }
        }
    };
    check_role(e.w13_format, e.w13_layout, e.w13_scale, e.gate_up, true,
               w13_rows(e.gate_up, inter), hidden, inter);
    check_role(e.w2_format, e.w2_layout, e.w2_scale, e.gate_up, false, hidden, inter, inter);
}

std::vector<float> decode_scalar_f32(Storage storage, const std::byte* data, std::size_t bytes,
                                     std::size_t numel, std::string_view context, bool allow_fp8) {
    std::vector<float> out(numel);
    switch (storage) {
        case Storage::f32:
            if (bytes != numel * 4) {
                throw std::runtime_error(std::string(context) + ": f32 byte mismatch");
            }
            if (numel > 0) std::memcpy(out.data(), data, bytes);
            return out;
        case Storage::bf16:
            if (bytes != numel * 2) {
                throw std::runtime_error(std::string(context) + ": bf16 byte mismatch");
            }
            for (std::size_t i = 0; i < numel; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, data + i * 2, 2);
                out[i] = bf16_to_f32(bits);
            }
            return out;
        case Storage::f16:
            if (bytes != numel * 2) {
                throw std::runtime_error(std::string(context) + ": f16 byte mismatch");
            }
            for (std::size_t i = 0; i < numel; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, data + i * 2, 2);
                out[i] = f16_to_f32(bits);
            }
            return out;
        case Storage::fp8_e4m3:
            if (!allow_fp8) break;
            if (bytes != numel) {
                throw std::runtime_error(std::string(context) + ": fp8 byte mismatch");
            }
            for (std::size_t i = 0; i < numel; ++i) {
                out[i] = fp8_e4m3_to_f32(static_cast<uint8_t>(data[i]));
            }
            return out;
        case Storage::fp8_e5m2:
            if (!allow_fp8) break;
            if (bytes != numel) {
                throw std::runtime_error(std::string(context) + ": fp8_e5m2 byte mismatch");
            }
            for (std::size_t i = 0; i < numel; ++i) {
                out[i] = fp8_e5m2_to_f32(static_cast<uint8_t>(data[i]));
            }
            return out;
        case Storage::fp8_e8m0:
            if (!allow_fp8) break;
            if (bytes != numel) {
                throw std::runtime_error(std::string(context) + ": fp8_e8m0 byte mismatch");
            }
            for (std::size_t i = 0; i < numel; ++i) {
                out[i] = ue8m0_to_f32(static_cast<uint8_t>(data[i]));
            }
            return out;
        default:
            break;
    }
    throw std::runtime_error(std::string(context) + ": cannot be decoded as scalar f32");
}

}  // namespace seppia::weights
